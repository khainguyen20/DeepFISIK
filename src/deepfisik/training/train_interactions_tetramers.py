# Copyright (C) 2026, Jaqaman Lab - UTSouthwestern
#
# This file is part of DeepFISIK.
#
# DeepFISIK is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# DeepFISIK is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with DeepFISIK.  If not, see <http://www.gnu.org/licenses/>.

import torch
from deepfisik.models.gnn_tetramer import *
from deepfisik.losses.loss_tetramer import *
import numpy as np
from sklearn.metrics import mean_absolute_error
import time
import pandas as pd
import sys
from torch_geometric.nn import DataParallel
import torch.optim.lr_scheduler as lr_scheduler
import torch_geometric.transforms as T

from deepfisik.data.interaction_labels import INTERACTION_FIELDS
from deepfisik.models.checkpoint_heads import canonical_interaction_state
from deepfisik.training.interaction_batches import interaction_losses, parallel_device_ids


def train(device,train_loader, model, time_step, optimizer, criterion):
    model.train()

    lossesDC = []
    lossesAP2 = []
    lossesDR2 = []
    lossesAP3 = []
    lossesDR3 = []
    lossesAP4 = []
    lossesDR4 = []
    lossesRD = []
    lossesLF = []
    losses = []
    residuals_trainDC = []
    residuals_trainAP = []
    residuals_trainDR = []
    i = 0
    for train_data in train_loader:  # Iterate in batches over the training dataset.
        optimizer.zero_grad()  # Clear gradients.
        tModel = time.time()
        lossDC,lossAP2,lossAP3,lossAP4,lossDR2,lossDR3,lossDR4,lossRD,lossLF,loss = interaction_losses(
            model, train_data, device, time_step, criterion, "tetramer")

        tBack = time.time()
        loss.backward()  # Derive gradients.
        tOpt = time.time()
        optimizer.step()  # Update parameters based on gradients.

        losses.append(loss.item())
        lossesDC.append(lossDC.item())
        lossesAP2.append(lossAP2.item())
        lossesAP3.append(lossAP3.item())
        lossesAP4.append(lossAP4.item())
        lossesDR2.append(lossDR2.item())
        lossesDR3.append(lossDR3.item())
        lossesDR4.append(lossDR4.item())
        lossesRD.append(lossRD.item())
        lossesLF.append(lossLF.item())

    return np.mean(losses), np.mean(lossesDC), np.mean(lossesAP2),np.mean(lossesAP3),np.mean(lossesAP4), np.mean(lossesDR2),np.mean(lossesDR3),np.mean(lossesDR4),np.mean(lossesRD),np.mean(lossesLF)#, np.asarray(residuals_trainDC).flatten(), np.asarray(residuals_trainAP).flatten(), np.asarray(residuals_trainDR).flatten()

def test(device,loader, model, time_step,criterion):

    model.eval()

    lossesDC = []
    lossesAP2 = []
    lossesDR2 = []
    lossesAP3 = []
    lossesDR3 = []
    lossesAP4 = []
    lossesDR4 = []
    lossesRD = []
    lossesLF = []
    losses = []
    scores = []
    y_pred = 0
    y_true = 0
    results = []
    residuals_testDC = []
    residuals_testAP = []
    residuals_testDR = []

    with torch.no_grad():
        for test_data in loader:
            lossDC,lossAP2,lossAP3,lossAP4,lossDR2,lossDR3,lossDR4,lossRD,lossLF,loss = interaction_losses(
                model, test_data, device, time_step, criterion, "tetramer")

            losses.append(loss.item())
            lossesDC.append(lossDC.item())
            lossesAP2.append(lossAP2.item())
            lossesAP3.append(lossAP3.item())
            lossesAP4.append(lossAP4.item())
            lossesDR2.append(lossDR2.item())
            lossesDR3.append(lossDR3.item())
            lossesDR4.append(lossDR4.item())
            lossesRD.append(lossRD.item())
            lossesLF.append(lossLF.item())

    accuracy = np.mean(losses)
    accuracyDC = np.mean(lossesDC)
    accuracyAP2 = np.mean(lossesAP2)
    accuracyDR2 = np.mean(lossesDR2)
    accuracyAP3 = np.mean(lossesAP3)
    accuracyDR3 = np.mean(lossesDR3)
    accuracyAP4 = np.mean(lossesAP4)
    accuracyDR4 = np.mean(lossesDR4)
    accuracyRD = np.mean(lossesRD)
    accuracyLF = np.mean(lossesLF)
    results.append(accuracy)
    results.append(accuracyDC)
    results.append(accuracyAP2)
    results.append(accuracyAP3)
    results.append(accuracyAP4)
    results.append(accuracyDR2)
    results.append(accuracyDR3)
    results.append(accuracyDR4)
    results.append(accuracyRD)
    results.append(accuracyLF)

    return results#, np.asarray(residuals_testDC).flatten(), np.asarray(residuals_testAP).flatten(), np.asarray(residuals_testDR).flatten()

def train_testTetramers(
    device, train_loader, test_loader, model, time_step, model_params,savePath,date,checkpointFlag=False, edge_col_name=None,
    learning_rate=0.01, e_patience = 10, min_acc= 0.005, n_epochs=500, weight_decay = .01):
    t0 = time.time()

    gpu_ids = parallel_device_ids(device)
    if gpu_ids:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = DataParallel(model(model_params = model_params), device_ids=gpu_ids)
        model = model.to(device)
        print("Model is using GPU parallelization")
    else:
        if checkpointFlag == False:
            model = model(model_params = model_params).to(device)
            print('Not using old model')
        elif checkpointFlag == True:
            print('Using previous model')
            model = model(model_params = model_params).to(device)
            pathCheckpoint = '/project/biophysics/jaqaman_lab/interKinetics/knguyen/GNN/2024/2024_09_30_Run/model2/freezeModel/modelGNN_2024_09_20_dr0_l6_lr1e-4_99.pt'
            checkpoint = torch.load(pathCheckpoint,map_location=device)
            model.load_state_dict(canonical_interaction_state(checkpoint['model_state_dict'], 'tetramer'))
            print('Loaded model checkpoint: ',pathCheckpoint)
            print('Before: ')
            for name, param in model.named_parameters():
                print(name, param.requires_grad)

            for param in model.parameters():
                param.requires_grad = False

            for param in model.DCOut.parameters():
                param.requires_grad = True

            for name in INTERACTION_FIELDS["tetramer"]:
                for param in getattr(model, name + "Out").parameters():
                    param.requires_grad = True
            print('After: ')
            for name, param in model.named_parameters():
                print(name, param.requires_grad)

        if device.type == 'cuda':
            print("Using GPU")

    print(model)
    criterion = MultiMSETetramer().to(device)

    learnable_parameters = list(model.parameters())
    optimizer = torch.optim.Adam(learnable_parameters, lr=learning_rate, weight_decay = weight_decay, amsgrad = True)
    print('Using ADAM optimizer')

    stepSize = 15
    gammaValue = .4

    print('stepSize: ', stepSize)
    print('gammaValue: ', gammaValue)
    scheduler = lr_scheduler.StepLR(optimizer, step_size = stepSize, gamma = gammaValue)

    loss, train_score, test_score, test_pred, test_true = [], [], [], [], []

    lossDC = []
    lossAP2 = []
    lossDR2 = []
    lossAP3 = []
    lossDR3 = []
    lossAP4 = []
    lossDR4 = []
    lossRD = []
    lossLF = []

    train_scoreDC = []
    train_scoreAP2 = []
    train_scoreDR2 = []
    train_scoreAP3 = []
    train_scoreDR3 = []
    train_scoreAP4 = []
    train_scoreDR4 = []
    train_scoreRD = []
    train_scoreLF = []

    test_scoreDC = []
    test_scoreAP2 = []
    test_scoreDR2 = []
    test_scoreAP3 = []
    test_scoreDR3 = []
    test_scoreAP4 = []
    test_scoreDR4 = []
    test_scoreRD = []
    test_scoreLF = []

    residualTrainDC = []
    residualTrainAP = []
    residualTrainDR = []

    trainAccuracyResidualDC = []
    trainAccuracyResidualAP = []
    trainAccuracyResidualDR = []

    testAccuracyResidualDC = []
    testAccuracyResidualAP = []
    testAccuracyResidualDR = []

    for epoch in range(n_epochs):
        trainResults = train(device, train_loader, model, time_step, optimizer, criterion)
        loss += [trainResults[0]]
        lossDC += [trainResults[1]]
        lossAP2 += [trainResults[2]]
        lossAP3 += [trainResults[3]]
        lossAP4 += [trainResults[4]]
        lossDR2 += [trainResults[5]]
        lossDR3 += [trainResults[6]]
        lossDR4 += [trainResults[7]]
        lossRD += [trainResults[8]]
        lossLF += [trainResults[9]]
        train_validation = test(device, train_loader, model,time_step,criterion)
        trainAccuracy = train_validation#train_validation[0]
        train_score += [trainAccuracy[0]]
        train_scoreDC += [trainAccuracy[1]]
        train_scoreAP2 += [trainAccuracy[2]]
        train_scoreAP3 += [trainAccuracy[3]]
        train_scoreAP4 += [trainAccuracy[4]]
        train_scoreDR2 += [trainAccuracy[5]]
        train_scoreDR3 += [trainAccuracy[6]]
        train_scoreDR4 += [trainAccuracy[7]]
        train_scoreRD += [trainAccuracy[8]]
        train_scoreLF += [trainAccuracy[9]]
        test_validation = test(device,test_loader, model, time_step, criterion)
        testAccuracy = test_validation#test_validation[0]
        test_score += [testAccuracy[0]]
        test_scoreDC += [testAccuracy[1]]
        test_scoreAP2 += [testAccuracy[2]]
        test_scoreAP3 += [testAccuracy[3]]
        test_scoreAP4 += [testAccuracy[4]]
        test_scoreDR2 += [testAccuracy[5]]
        test_scoreDR3 += [testAccuracy[6]]
        test_scoreDR4 += [testAccuracy[7]]
        test_scoreRD += [testAccuracy[8]]
        test_scoreLF += [testAccuracy[9]]

        scheduler.step()

        if (epoch+1)%10==0:
            print(f'Epoch: {epoch+1:03d}, Loss: {loss[-1]:.4f}, Train: {train_score[-1]:.4f}, Test: {test_score[-1]:.4f}')

        results = pd.DataFrame({
            'loss': loss, 'lossDC':lossDC,'lossAP2':lossAP2,'lossAP3':lossAP3,'lossAP4':lossAP4,'lossDR2':lossDR2,'lossDR3':lossDR3,'lossDR4':lossDR4,'lossRD':lossRD,'lossLF':lossLF,
            'train_score': train_score, 'train_scoreDC': train_scoreDC,'train_scoreAP2': train_scoreAP2,'train_scoreAP3': train_scoreAP3,'train_scoreAP4': train_scoreAP4,'train_scoreDR2': train_scoreDR2,'train_scoreDR3': train_scoreDR3,'train_scoreDR4': train_scoreDR4,'train_scoreRD':train_scoreRD,'train_scoreLF':train_scoreLF,
            'test_score': test_score, 'test_scoreDC': test_scoreDC, 'test_scoreAP2': test_scoreAP2,'test_scoreAP3': test_scoreAP3,'test_scoreAP4': test_scoreAP4, 'test_scoreDR2': test_scoreDR2,'test_scoreDR3': test_scoreDR3,'test_scoreDR4': test_scoreDR4,'test_scoreRD':test_scoreRD,'test_scoreLF':test_scoreLF,
            'time':(time.time()-t0)/60
        })

        results.to_csv(savePath+'/intermediateResults/IntermediateResults_'+date+'.csv')

        torch.save(model, savePath+'/models/modelGNN_'+date+'_'+str(epoch)+'.pt')

        if isinstance(model, DataParallel):
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'loss_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': loss[-1],
                }, savePath+'/checkpoints/modelGNN_'+date+'_'+str(epoch)+'.pt')
        else:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': loss[-1],
                }, savePath+'/checkpoints/modelGNN_'+date+'_'+str(epoch)+'.pt')

    return model, results#, residualTrainCSV, trainAccuracyResidualCSV, testAccuracyResidualCSV

def visualize_loss(results):
    fig = go.Figure()

    fig.add_trace(go.Scatter(x=results.index, y=results['train_score'], name = 'train_score'))
    fig.add_trace(go.Scatter(x=results.index, y=results['test_score'], name = 'test_score'))
    fig.add_trace(go.Scatter(x=results.index, y=results['loss'], name = 'loss'))

    fig.update_yaxes(title_text='Score')
    fig.update_xaxes(title_text="Epoch")

    fig.update_yaxes(range=[0,1.3*max([max(results[c]) for c in ['loss', 'train_score', 'test_score']])])

    return fig
