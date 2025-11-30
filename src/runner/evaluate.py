import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from configuration import config
from model.bert_classifier import ProductClassifier
from preprocess.dataset import DatasetType, get_dataloader
from runner.predict import predict_batch


def evaluate_model(model, dataloader, device):
    all_labels = []
    all_predictions = []
    for batch in tqdm(dataloader, desc="评估"):
        inputs = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        label = batch["label"].tolist()
        predict_result = predict_batch(inputs, attention_mask, model)
        all_labels.extend(label)
        all_predictions.extend(predict_result)
    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, average="weighted")
    recall = recall_score(all_labels, all_predictions, average="weighted")
    f1 = f1_score(all_labels, all_predictions, average="weighted")
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def run_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ProductClassifier().to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "best.pt"))

    dataloader = get_dataloader(DatasetType.TEST)

    result = evaluate_model(model, dataloader, device)
    print("==========评估结果==========")
    print(f"准确率：{result['accuracy']:4f}")
    print(f"精确率：{result['precision']:4f}")
    print(f"召回率：{result['recall']:4f}")
    print(f"f1：{result['f1']:4f}")
    print("==========评估结束==========")
