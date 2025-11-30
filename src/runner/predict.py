import torch
from transformers import AutoTokenizer

from configuration import config
from model.bert_classifier import ProductClassifier
from preprocess.dataset import DatasetType, get_dataset


def predict_batch(input_ids, attention_mask, model):
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        predicts = torch.argmax(outputs, dim=1)
        return predicts.tolist()


def predict(text, model, tokenizer, device, class_label):
    encoded = tokenizer(
        [text],
        padding="max_length",
        truncation=True,
        max_length=config.SEQ_LEN,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    batch_rusult = predict_batch(input_ids, attention_mask, model)
    result = batch_rusult[0]
    return class_label.int2str(result)


def run_predict():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ProductClassifier().to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "best.pt"))
    tokenizer = AutoTokenizer.from_pretrained(
        config.PRE_TRAINED_DIR / "bert-base-chinese"
    )

    dataset = get_dataset(DatasetType.TRAIN)
    class_label = dataset.features["label"]

    print("开始预测")
    print("请输入要预测的商品名称")
    while True:
        text = input(">")
        if text in ["q", "quit"]:
            break
        if text is None:
            continue
        clazz = predict(text, model, tokenizer, device, class_label)
        print("所属类别为：", clazz)
