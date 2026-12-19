import torch
from load_data import train_dataset, test_dataset
from preprocessing import build_features
from cnn_model import TinyWhaleCNN
from perch_model import build_perch_embeddings, PerchClassifier


if __name__ == "__main__":
    X_train_stft, y_train_stft = build_features(train_dataset)
    X_test_stft, y_test_stft = build_features(test_dataset)

    cnn = TinyWhaleCNN()
    cnn.contrastive_train(X_train_stft)
    cnn_acc = cnn.test(X_train_stft, y_train_stft, X_test_stft, y_test_stft)
    torch.save(cnn.state_dict(), "data/tinywhale_cnn.pt")

    X_train_perch, y_train_perch = build_perch_embeddings(train_dataset)
    X_test_perch, y_test_perch = build_perch_embeddings(test_dataset)

    num_classes = len(torch.unique(y_train_perch))
    perch = PerchClassifier(embed_dim=X_train_perch.shape[1], num_classes=num_classes)
    perch.train_classifier(X_train_perch, y_train_perch)
    perch_acc = perch.test(X_test_perch, y_test_perch)
    torch.save(perch.state_dict(), "data/perch_classifier.pt")

    print(f"TinyWhaleCNN accuracy: {cnn_acc:.4f}")
    print(f"Perch v2 accuracy:     {perch_acc:.4f}")