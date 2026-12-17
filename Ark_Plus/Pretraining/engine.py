
import os
import sys
import shutil
import time
import numpy as np
from optparse import OptionParser
from tqdm import tqdm
import copy


from models import build_omni_model, save_checkpoint
from utils import metric_AUROC, cosine_scheduler
from sklearn.metrics import accuracy_score

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, RandomSampler
#from torch.optim.lr_scheduler import ReduceLROnPlateau
from trainer import train_one_epoch, test_classification, evaluate, train_one_epoch_interleaved
#import segmentation_models_pytorch as smp
from utils import cosine_anneal_schedule,dice,mean_dice_coef

from timm.scheduler import create_scheduler
from lr_schedule import WarmupCosineScheduler
from timm.optim import create_optimizer
from timm.utils import NativeScaler, get_state_dict, ModelEma

from functools import partial
import torch.nn as nn

# import wandb

sys.setrecursionlimit(40000)

def omni_engine(args, model_path, output_path, dataset_list, datasets_config, dataset_train_list, dataset_val_list, dataset_test_list):
    device = torch.device(args.device)
    cudnn.benchmark = True
    _seed = os.environ.get('ARK_SEED')
    if _seed not in (None, ''):
        import random as _random
        _random.seed(int(_seed)); np.random.seed(int(_seed)); torch.manual_seed(int(_seed)); torch.cuda.manual_seed_all(int(_seed))
        print('[seed] ARK_SEED = {} (python, numpy, torch, cuda)'.format(_seed))

    # logs
    exp = 'Ark_Plus'
    for dataset in dataset_list:
        exp += '_' + dataset 
    model_path = os.path.join(model_path, exp)
    model_path = os.path.join(model_path, args.exp_name)
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    log_file = os.path.join(model_path, "train.log")
    output_file = os.path.join(output_path, exp+"_"+args.exp_name+"_results.txt")

    # dataloaders for pretraining
    # per-dataset overrides from datasets_config.yaml: dims (2|3), batch_size, accum_steps, drr_head
    is_3d_list = [datasets_config[d].get('dims', 2) == 3 for d in dataset_list]
    bs_list = [datasets_config[d].get('batch_size', args.batch_size) for d in dataset_list]
    data_loader_list_train = []
    for k, d in enumerate(dataset_train_list):
        _cap = datasets_config[dataset_list[k]].get('batches_per_epoch')
        if _cap and int(_cap) * bs_list[k] < len(d):
            _sampler = RandomSampler(d, replacement=False, num_samples=int(_cap) * bs_list[k])
            data_loader_list_train.append(DataLoader(dataset=d, batch_size=bs_list[k], sampler=_sampler,
                                            num_workers=args.workers, pin_memory=True))
            print('[cap] {}: {} of {} training samples per epoch ({} batches), a new random subset each epoch'.format(
                dataset_list[k], int(_cap) * bs_list[k], len(d), int(_cap)))
        else:
            data_loader_list_train.append(DataLoader(dataset=d, batch_size=bs_list[k], shuffle=True,
                                            num_workers=args.workers, pin_memory=True))
    data_loader_list_val = []
    for k, dv in enumerate(dataset_val_list):
        data_loader_list_val.append(DataLoader(dataset=dv, batch_size=bs_list[k], shuffle=False,
                                        num_workers=args.workers, pin_memory=True))
    data_loader_list_test = []
    for k, dt in enumerate(dataset_test_list): 
        data_loader_list_test.append(DataLoader(dataset=dt, batch_size=bs_list[k] if is_3d_list[k] else int(args.batch_size/2), shuffle=False,
                                        num_workers=args.workers, pin_memory=True))

    num_classes_list = [len(datasets_config[dataset]['diseases']) for dataset in dataset_list]
    # extra DRR heads (one per 3D dataset with drr_head: true), appended after all dataset heads
    drr_head_index = {}
    for k, d in enumerate(dataset_list):
        if datasets_config[d].get('drr_head', False):
            drr_head_index[k] = len(num_classes_list)
            num_classes_list.append(len(datasets_config[d]['diseases']))
    print("num_classes_list:", num_classes_list)
    if drr_head_index:
        print("DRR heads (dataset index -> head index):", drr_head_index)


    # training setups
    _ct_ch = [len((datasets_config[d].get('dataset_kwargs') or {}).get('hu_windows') or [None]) for d in dataset_list if datasets_config[d].get('dims', 2) == 3]
    if len(set(_ct_ch)) > 1:
        raise RuntimeError('all 3D datasets must use the same number of hu_windows: {}'.format(_ct_ch))
    args.ct_channels = _ct_ch[0] if _ct_ch else 1
    print('[ct_channels] CT input channels: {}'.format(args.ct_channels))
    model = build_omni_model(args, num_classes_list)
    teacher = build_omni_model(args, num_classes_list)     
    print(model)

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        teacher = torch.nn.DataParallel(teacher)
    model.to(device)
    teacher.to(device)
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Student and Teacher are built: they are both {args.model_name} network.")

    # momentum parameter is increased to 1. during training with a cosine schedule
    if args.ema_mode == "epoch":
        momentum_schedule = cosine_scheduler(args.momentum_teacher, 1,
                                               args.pretrain_epochs, len(dataset_list))
    elif args.ema_mode == "iteration":
        iters_per_epoch = 0
        for d in data_loader_list_train:
            iters_per_epoch += len(d)
        momentum_schedule = cosine_scheduler(args.momentum_teacher, 1,
                                               args.pretrain_epochs, iters_per_epoch)
    optimizer = create_optimizer(args, model)
    optimizer_3d = (create_optimizer(args, model)   # own momentum buffer for CT steps in mixed 2D+3D runs
                    if (args.lr_scale_3d != 1.0 and any(is_3d_list) and not all(is_3d_list)) else None)
    if optimizer_3d is not None:
        print('[modality optimizers] X-ray steps: optimizer (lr x1); CT steps: optimizer_3d (lr x{:g}), separate momentum'.format(args.lr_scale_3d))
    _ct_clip = {'n': 0, 'clipped': 0, 'norms': []}
    _ct_opt = optimizer_3d if optimizer_3d is not None else (optimizer if all(is_3d_list) else None)   # CT-only runs: the one optimizer
    if _ct_opt is not None and args.clip_grad_3d > 0:   # clip CT updates
        _ct_step = _ct_opt.step
        def _ct_clipped_step(*a, **k):
            _nrm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_3d))
            _ct_clip['n'] += 1
            _ct_clip['norms'].append(_nrm)
            _ct_clip['clipped'] += int(_nrm > args.clip_grad_3d)
            return _ct_step(*a, **k)
        _ct_opt.step = _ct_clipped_step
        print('[modality optimizers] CT updates: gradient norm clipped to {:g}'.format(args.clip_grad_3d))
    lr_scheduler = WarmupCosineScheduler(optimizer, args.pretrain_epochs, args.warmup_epochs, args.warmup_lr, args.lr, args.min_lr)
    print(lr_scheduler.describe())

    def set_pretrained_frozen(frozen):
        # new_param_names is set by unified_swin.load_ark_checkpoint (3D stem, dim embedding, new heads)
        core = model.module if hasattr(model, 'module') else model
        new_names = getattr(core, 'new_param_names', set())
        if not new_names:
            return
        for n, p in core.named_parameters():
            p.requires_grad = (not frozen) or (n in new_names)

    start_epoch = 0
    init_loss = 999999
    best_val_loss = init_loss
    save_model_path = os.path.join(model_path, exp)

    if args.mode == "train":
        if args.resume:
            resume = save_model_path + '.pth.tar'
            if os.path.isfile(resume):
                print("=> loading checkpoint '{}'".format(resume))
                try:
                    checkpoint = torch.load(resume, map_location='cpu', weights_only=False)
                except TypeError:  # torch < 1.13
                    checkpoint = torch.load(resume, map_location='cpu')
                start_epoch = checkpoint['epoch']
                init_loss = checkpoint['lossMIN']
                state_dict = checkpoint['state_dict']
                teacher_state_dict = checkpoint['teacher']
                
                if args.reinit_heads: 
                    for k in model.state_dict().keys():
                        if k.startswith('omni_heads.'):
                            print(f"Removing key {k} from pretrained checkpoint")
                            del state_dict[k]


                model.load_state_dict(state_dict, strict=True)
                teacher.load_state_dict(teacher_state_dict, strict=True)
                lr_scheduler.load_state_dict(checkpoint['scheduler'])
                optimizer.load_state_dict(checkpoint['optimizer'])
                if optimizer_3d is not None and checkpoint.get('optimizer_3d'):
                    optimizer_3d.load_state_dict(checkpoint['optimizer_3d'])
                print("=> loaded checkpoint '{}' (epoch={:04d}, val_loss={})"
                        .format(resume, start_epoch, init_loss))
                start_epoch += 1
            else:
                print("=> no checkpoint found at '{}'".format(args.resume))
        
            # wandb.init(
            #     # set the wandb project where this run will be logged
            #     project=exp+'_'+args.exp_name,
            #     resume=True
            # )
        # else:
        #     # start a new wandb run to track this script
        #     wandb.init(
        #         # set the wandb project where this run will be logged
        #         project=exp+'_'+args.exp_name,
                
        #         # track hyperparameters and run metadata
        #         config={
        #         "learning_rate": args.lr,
        #         "architecture": args.model_name,
        #         "dataset": exp,
        #         "epochs": args.pretrain_epochs,
        #         }
        #     )

        with open(log_file, 'a') as log:
                log.write(str(args))
        log.close()

        test_results,test_results_teacher = [],[]
        it = start_epoch * len(dataset_list)
        
        for epoch in range(start_epoch, args.pretrain_epochs):
            current_lr = lr_scheduler.step(epoch)
            print('Epoch {:04d}: lr = {:.6g}'.format(epoch, current_lr))
            if args.lr_scale_3d != 1.0 and any(is_3d_list):
                print('Epoch {:04d}: lr for CT datasets = {:.6g} (x{:g})'.format(epoch, current_lr * args.lr_scale_3d, args.lr_scale_3d))
            with open(log_file, 'a') as _lr_log:
                _lr_log.write('Epoch {:04d}: lr = {:.6g}\n'.format(epoch, current_lr))
            warmup_3d = epoch < args.freeze_pretrained_epochs
            set_pretrained_frozen(warmup_3d)
            _interleave = bool(getattr(args, 'interleave', False)) and any(is_3d_list) and not all(is_3d_list) and not warmup_3d
            if _interleave:   # mixed 2D+3D: batches of all datasets interleaved through the epoch
                _tasks = []
                for _k, _dl in enumerate(data_loader_list_train):
                    if datasets_config[dataset_list[_k]].get('accum_steps', 1) != 1:
                        raise RuntimeError('--interleave supports accum_steps 1 only ({})'.format(dataset_list[_k]))
                    _o = optimizer_3d if (optimizer_3d is not None and is_3d_list[_k]) else optimizer
                    for _g in _o.param_groups:
                        _g['lr'] = current_lr * (args.lr_scale_3d if is_3d_list[_k] else 1.0)
                    _crit = torch.nn.CrossEntropyLoss() if datasets_config[dataset_list[_k]]['task_type'] == 'multi-class classification' else torch.nn.BCEWithLogitsLoss()
                    _tasks.append(dict(head=_k, name=dataset_list[_k], loader=_dl, criterion=_crit, optimizer=_o, drr_head_n=drr_head_index.get(_k)))
                if epoch == start_epoch:
                    print('[interleave] mixing {} batches per epoch: {}'.format(sum(len(t['loader']) for t in _tasks), {t['name']: len(t['loader']) for t in _tasks}))
                train_one_epoch_interleaved(model, _tasks, device, epoch, args.ema_mode, teacher, momentum_schedule, it,
                                            w_xdim=args.w_xdim, use_amp=args.amp)
                it += len(dataset_list)
            for i, data_loader in enumerate([] if _interleave else data_loader_list_train):
                if warmup_3d and not is_3d_list[i]:
                    it += 1   # keep the momentum schedule aligned; 2D datasets have nothing new to train yet
                    continue
                criterion = torch.nn.CrossEntropyLoss() if datasets_config[dataset_list[i]]['task_type'] == "multi-class classification" else torch.nn.BCEWithLogitsLoss()
                _opt = optimizer_3d if (optimizer_3d is not None and is_3d_list[i]) else optimizer
                for _g in _opt.param_groups:   # per-modality learning rate (and, in mixed runs, per-modality optimizer)
                    _g['lr'] = current_lr * (args.lr_scale_3d if is_3d_list[i] else 1.0)
                train_one_epoch(model, i, dataset_list[i], data_loader, device, criterion, _opt, epoch, args.ema_mode, teacher, momentum_schedule, it,
                                drr_head_n=drr_head_index.get(i), w_xdim=args.w_xdim,
                                accum_steps=datasets_config[dataset_list[i]].get('accum_steps', 1), use_amp=args.amp)
                it += 1
                if getattr(args, 'focus_eval', False) and (epoch % args.test_epoch == 0 or epoch + 1 == args.pretrain_epochs):
                    _focus_file = os.path.join(output_path, exp + "_" + args.exp_name + "_focus.csv")
                    _new_file = not os.path.exists(_focus_file)
                    with open(_focus_file, 'a') as _ff:
                        if _new_file:
                            _ff.write("epoch,after_phase,eval_dataset,state,student_mAUC,teacher_mAUC\n")
                        for _j, _ds in enumerate(dataset_list):
                            _mc = datasets_config[_ds]['task_type'] == "multi-class classification"
                            _ys, _ps = test_classification(model, _j, data_loader_list_test[_j], device, _mc, is_3d=is_3d_list[_j])
                            _yt, _pt = test_classification(teacher, _j, data_loader_list_test[_j], device, _mc, is_3d=is_3d_list[_j])
                            if _ds == "CheXpert":
                                _dis = datasets_config[_ds]['diseases']
                                _idx = [_dis.index(c) for c in datasets_config['CheXpert']['test_diseases_name']]
                                _ys, _ps, _yt, _pt = _ys[:, _idx], _ps[:, _idx], _yt[:, _idx], _pt[:, _idx]
                            _s = float(np.mean(metric_AUROC(_ys, _ps, _ys.shape[1])))
                            _t = float(np.mean(metric_AUROC(_yt, _pt, _yt.shape[1])))
                            _ff.write("{},{},{},{},{:.4f},{:.4f}\n".format(epoch, dataset_list[i], _ds, "focused" if _j == i else "unfocused", _s, _t))
                    print("[focus_eval] epoch {:04d}: tested all datasets after the {} phase".format(epoch, dataset_list[i]))
                    model.train()
            if _ct_clip['n']:
                _m = 'Epoch {:04d}: CT grad norm median {:.3g}, max {:.3g}; clipped {}/{} CT steps (max_norm {:g})'.format(
                    epoch, float(np.median(_ct_clip['norms'])), max(_ct_clip['norms']), _ct_clip['clipped'], _ct_clip['n'], args.clip_grad_3d)
                print(_m)
                with open(log_file, 'a') as _log:
                    _log.write(_m + '\n')
                _ct_clip.update(n=0, clipped=0, norms=[])
            val_loss_list = []
            for i, dv in enumerate(data_loader_list_val):
                criterion = torch.nn.CrossEntropyLoss() if datasets_config[dataset_list[i]]['task_type'] == "multi-class classification" else torch.nn.BCEWithLogitsLoss()
                val_loss = evaluate(model, i, dv, device, criterion, dataset_list[i])
                val_loss_list.append(val_loss)
                # wandb.log({"val_loss_{}".format(dataset_list[i]): val_loss})
            
            if not np.all(np.isfinite(val_loss_list)):   # NaN guard: stop before overwriting the last good checkpoint
                _msg = 'STOPPED at epoch {:04d}: non-finite validation loss {} for {} (training diverged; last good checkpoint kept)'.format(epoch, val_loss_list, dataset_list)
                print(_msg)
                with open(log_file, 'a') as _log:
                    _log.write(_msg + '\n')
                raise RuntimeError(_msg)
            avg_val_loss = np.average(val_loss_list)
            if args.val_loss_metric == "average":
                val_loss_metric = avg_val_loss
            else:
                val_loss_metric = val_loss_list[dataset_list.index(args.val_loss_metric)]
            pass  # lr is set at the start of each epoch by WarmupCosineScheduler (no val-loss dependence)
            
            # wandb.log({"avg_val_loss": avg_val_loss})
            
            print("Epoch {:04d}: avg_val_loss {:.5f}, saving model to {}".format(epoch, avg_val_loss,save_model_path))
            save_checkpoint({
                    'epoch': epoch,
                    'lossMIN': val_loss_list,
                    'state_dict': model.state_dict(),
                    'teacher': teacher.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'optimizer_3d': (optimizer_3d.state_dict() if optimizer_3d is not None else None),
                    'scheduler': lr_scheduler.state_dict(),
                    },  filename=save_model_path)

            with open(log_file, 'a') as log:
                log.write("Epoch {:04d}: avg_val_loss = {:.5f} \n".format(epoch, avg_val_loss))
                log.write("     Datasets  : " + str(dataset_list) + "\n")
                log.write("     Val Losses: " + str(val_loss_list) + "\n")
                log.close()
  

            if epoch % args.test_epoch == 0 or epoch+1 == args.pretrain_epochs:
                save_checkpoint({
                     'epoch': epoch,
                     'lossMIN': val_loss_list,
                     'state_dict': model.state_dict(),
                     'teacher': teacher.state_dict(),
                     'optimizer': optimizer.state_dict(),
                     'optimizer_3d': (optimizer_3d.state_dict() if optimizer_3d is not None else None),
                     'scheduler': lr_scheduler.state_dict(),
                     },  filename=save_model_path+str(epoch))
                with open(output_file, 'a') as writer:
                    writer.write("Omni-pretraining stage:\n")
                    writer.write("Epoch {:04d}:\n".format(epoch))
                    t_res, t_res_teacher = [],[]
                    for i, dataset in enumerate(dataset_list):
                        writer.write("{} Validation Loss = {:.5f}:\n".format(dataset, val_loss_list[i]))
                        diseases = datasets_config[dataset]['diseases']
                        print(">>{} Disease = {}".format(dataset, diseases))
                        writer.write("{} Disease = {}\n".format(dataset, diseases))

                        multiclass =  datasets_config[dataset]['task_type'] == "multi-class classification"
                        y_test, p_test = test_classification(model, i, data_loader_list_test[i], device, multiclass, is_3d=is_3d_list[i])
                        y_test_teacher, p_test_teacher = test_classification(teacher, i, data_loader_list_test[i], device, multiclass, is_3d=is_3d_list[i])
                        if multiclass:
                            acc = accuracy_score(np.argmax(y_test.cpu().numpy(),axis=1),np.argmax(p_test.cpu().numpy(),axis=1))
                            acc_teacher = accuracy_score(np.argmax(y_test_teacher.cpu().numpy(),axis=1),np.argmax(p_test_teacher.cpu().numpy(),axis=1))
                            print(">>{}:Student ACCURACY = {}, \nTeacher ACCURACY = {}\n".format(dataset,acc, acc_teacher))
                            writer.write(
                                "\n{}: Student ACCURACY = {}, \nTeacher ACCURACY = {}\n".format(dataset, np.array2string(np.array(acc), precision=4, separator='\t'), np.array2string(np.array(acc_teacher), precision=4, separator='\t')))   
                            t_res.append(acc)
                            t_res_teacher.append(acc_teacher)

                        if dataset == "CheXpert":
                            test_diseases_name = datasets_config['CheXpert']['test_diseases_name']
                            test_diseases = [diseases.index(c) for c in test_diseases_name]
                            y_test = copy.deepcopy(y_test[:,test_diseases])
                            p_test = copy.deepcopy(p_test[:, test_diseases])
                            individual_results = metric_AUROC(y_test, p_test, len(test_diseases)) 
                            y_test_teacher = copy.deepcopy(y_test_teacher[:,test_diseases])
                            p_test_teacher = copy.deepcopy(p_test_teacher[:, test_diseases])
                            individual_results_teacher = metric_AUROC(y_test_teacher, p_test_teacher, len(test_diseases)) 
                        else: 
                            individual_results = metric_AUROC(y_test, p_test, len(diseases))
                            individual_results_teacher = metric_AUROC(y_test_teacher, p_test_teacher, len(diseases)) 
                        print(">>{}:Student AUC = {}, \nTeacher AUC = {}\n".format(dataset, np.array2string(np.array(individual_results), precision=4, separator='\t'),np.array2string(np.array(individual_results_teacher), precision=4, separator='\t')))
                        writer.write(
                            "\n{}: Student AUC = {}, \nTeacher AUC = {}\n".format(dataset, np.array2string(np.array(individual_results), precision=4, separator='\t'),np.array2string(np.array(individual_results_teacher), precision=4, separator='\t')))
                        mean_over_all_classes = np.array(individual_results).mean()
                        mean_over_all_classes_teacher = np.array(individual_results_teacher).mean()
                        print(">>{}: Student mAUC = {:.4f}, Teacher mAUC = {:.4f}".format(dataset, mean_over_all_classes,mean_over_all_classes_teacher))
                        writer.write("{}: Student mAUC = {:.4f}, Teacher mAUC = {:.4f}\n".format(dataset, mean_over_all_classes,mean_over_all_classes_teacher))
                        t_res.append(mean_over_all_classes)
                        t_res_teacher.append(mean_over_all_classes_teacher)
                        
                    writer.close()

                    test_results.append(t_res)
                    test_results_teacher.append(t_res_teacher)
        
                    print("Omni-pretraining stage: \nStudent meanAUC = \n{} \nTeacher meanAUC = \n{}\n".format(test_results, test_results_teacher))
        with open(output_file, 'a') as writer:
            writer.write("Omni-pretraining stage: \nStudent meanAUC = \n{} \nTeacher meanAUC = \n{}\n".format(np.array2string(np.array(test_results), precision=4, separator='\t'),np.array2string(np.array(test_results_teacher), precision=4, separator='\t')))
        writer.close()
