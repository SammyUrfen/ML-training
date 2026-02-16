import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


class TitanicNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(TitanicNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_dim)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        x = self.softmax(x)
        return x


class TitanicDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def evaluate_model(model, dataloader):
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad():  # No need to track gradients during evaluation
        for inputs, labels in dataloader:
            inputs, labels = inputs.float(), labels.long()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


def main():
    # Load the data
    df = pd.read_csv('train.csv')
    labels = df['Survived']
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin', 'Survived'], axis=1)  # Remove more non-numeric columns

    # Handle missing values
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Fare'] = df['Fare'].fillna(df['Fare'].mean())
    
    # One-hot encode categorical columns
    df = pd.get_dummies(df, columns=['Sex', 'Embarked'])

    # Scale the numerical data
    scaler = StandardScaler()
    df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

    # Convert to numpy array and ensure float type
    X = df.values.astype('float32')
    y = labels.values.astype('int64')

    dataset = TitanicDataset(X, y)
    batch_size = 128
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    total_datapoints = 0
    for batch in dataloader:
        total_datapoints += len(batch[0])

    assert total_datapoints == len(df)


    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)


    model = TitanicNet(input_dim=df.shape[1], output_dim=2)
    loss_func = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):  # loop over the dataset multiple times
        for batch in dataloader:
            inputs, labels = batch
            inputs, labels = inputs.float(), labels.long()

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()

        # Print statistics
        train_acc = evaluate_model(model, train_loader)
        val_acc = evaluate_model(model, val_loader)
        print(f'Epoch {epoch+1}, Loss: {loss.item():.3f}, Train Acc: {train_acc:.3f}, Val Acc: {val_acc:.3f}')


    print('Finished Training')


    test_df = pd.read_csv('test.csv')
    labels = test_df['Survived']
    test_df = test_df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin', 'Survived'], axis=1)  # Remove more non-numeric columns

    # Handle missing values
    test_df['Age'] = test_df['Age'].fillna(test_df['Age'].mean())
    test_df['Fare'] = test_df['Fare'].fillna(test_df['Fare'].mean())
    
    # One-hot encode categorical columns
    test_df = pd.get_dummies(test_df, columns=['Sex', 'Embarked'])

    # Scale the numerical data
    scaler = StandardScaler()
    test_df[['Age', 'Fare']] = scaler.fit_transform(test_df[['Age', 'Fare']])

    # Convert to numpy array and ensure float type
    X = test_df.values.astype('float32')
    y = labels.values.astype('int64')

    # Ensure test data has same columns as training data
    for col in df.columns:
        if col not in test_df.columns:
            test_df[col] = 0

    # Reorder columns to match training data
    test_df = test_df[df.columns]

    # Scale numerical data
    test_df[['Age', 'Fare']] = scaler.transform(test_df[['Age', 'Fare']])

    # Convert to tensor
    X_test = torch.tensor(test_df.values, dtype=torch.float32)

    # Get predictions
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        _, predicted = torch.max(outputs.data, 1)
    
    # Create submission DataFrame
    submission = pd.DataFrame({
        'PassengerId': pd.read_csv('test.csv')['PassengerId'],
        'Survived': predicted.numpy()
    })
    
    submission.to_csv('submission.csv', index=False)
    print('Created submission file')

if __name__ == "__main__":
    main()