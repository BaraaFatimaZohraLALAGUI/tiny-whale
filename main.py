from preprocessing import metadata_csv, build_features
from load_data import train_dataset, test_dataset
import os
import torch


if __name__ == '__main__':
    os.makedirs('data', exist_ok = True)
    train_csv = 'data/metadata_train.csv'
    test_csv = 'data/metadata_test.csv'
    metadata_csv(train_csv, train_dataset)
    metadata_csv(test_csv, test_dataset)

    X_train, y_train = build_features(train_dataset)
    X_test, y_test = build_features(test_dataset)
    torch.save({"X": X_train, "y": y_train}, "data/stft_train.pt")
    torch.save({"X": X_test, "y": y_test}, "data/stft_test.pt")
    print(X_train.shape, X_test.shape)
