'''
Training and validation with cross entropy.
'''

import torch
from torch.nn import functional as F

from Losses.loss import cross_entropy
from sklearn.metrics import accuracy_score

loss_function_dict = {
    'CE': cross_entropy,
}

def test_single_epoch(epoch,
                      model,
                      test_val_loader,
                      device,
                      loss_function='CE',

                      num_classes=10):
    '''
    Util method for testing a model for a single epoch.
    '''
    model.eval()
    loss = 0
    num_samples = 0
    with torch.no_grad():
        for i, (data, labels) in enumerate(test_val_loader):
            data = data.to(device)
            labels = labels.to(device)

            logits = model(data)
            loss += loss_function_dict[loss_function](logits, labels, num_classes=num_classes, device=device).item()
            num_samples += len(data)

    print('======> Test set loss: {:.4f}'.format(
        loss / num_samples))
    return loss / num_samples


def train_single_epoch(epoch,
                       model,
                       train_loader,
                       optimizer,
                       device,
                       loss_function='CE',

                       loss_mean=False,
                       num_classes=10):
    '''
    Util method for training a model for a single epoch.
    '''
    log_interval = 30
    model.train()
    train_loss = 0
    num_samples = 0
    for batch_idx, (data, labels) in enumerate(train_loader):
        data = data.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(data)
        loss = loss_function_dict[loss_function](logits, labels, num_classes=num_classes, device=device)

        if loss_mean:
            loss = loss / len(data)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        train_loss += loss.item() * (len(data) if loss_mean else 1)
        optimizer.step()
        num_samples += len(data)

        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader) * len(data),
                100. * batch_idx / len(train_loader),
                loss.item()))

    print('====> Epoch: {} Average loss: {:.4f}'.format(
        epoch, train_loss / num_samples))
    
    return train_loss / num_samples

def train_mask_epoch(epoch,
                       model,
                       train_loader,
                       optimizer,
                       device,
                       loss_function='CE',

                       loss_mean=False,
                       sparsity=0,
                       num_classes=10):
    '''
    Util method for training a model for a single epoch.
    '''
    log_interval = 30
    model.train()
    train_loss = 0
    num_samples = 0

    weight = model.fc.fc1.weight
    mask1 = torch.rand(weight.shape, device=device) > sparsity
    saved = weight.detach()[~mask1].clone()

    labels_list = []
    predictions_list = []
    confidence_vals_list = []

    for batch_idx, (data, labels) in enumerate(train_loader):
        data = data.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.no_grad():
            weight.masked_fill_(~mask1, 0)
        logits = model(data)
        loss = loss_function_dict[loss_function](logits, labels,  device=device)

        if loss_mean:
            loss = loss / len(data)

        loss.backward()
        weight.grad.masked_fill_(~mask1, 0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        train_loss += loss.item() * (len(data) if loss_mean else 1)
        optimizer.step()
        num_samples += len(data)

        # Keep masked entries unchanged even with SGD momentum and weight decay.
        with torch.no_grad():
            weight[~mask1] = saved
            momentum = optimizer.state[weight].get("momentum_buffer")
            if momentum is not None:
                momentum.masked_fill_(~mask1, 0)

        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader) * len(data),
                100. * batch_idx / len(train_loader),
                loss.item()))
            
        softmax = F.softmax(logits, dim=1)
        confidence_vals, predictions = torch.max(softmax, dim=1)

        labels_list.extend(labels.cpu().numpy().tolist())
        predictions_list.extend(predictions.cpu().numpy().tolist())
        confidence_vals_list.append(confidence_vals)
    
    acc = accuracy_score(labels_list, predictions_list)
    confidence_vals_list = torch.cat(confidence_vals_list, dim=0)
    conf = confidence_vals_list.mean()

    print('====> Epoch: {} Average loss: {:.4f}'.format(
        epoch, train_loss / num_samples))
    return train_loss / num_samples,acc,conf
