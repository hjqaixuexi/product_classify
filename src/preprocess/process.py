from datasets import ClassLabel, load_dataset
from transformers import AutoTokenizer

from configuration import config


def process_data():
    print("开始处理数据")
    # 加载数据集 - 需要将Path对象转换为字符串
    dataset_dict = load_dataset(
        "csv",
        data_files={
            "train": str(config.RAW_DATA_DIR / "train.txt"),
            "test": str(config.RAW_DATA_DIR / "test.txt"),
            "valid": str(config.RAW_DATA_DIR / "valid.txt"),
        },
        delimiter="\t",  # 指定制表符分隔
    )
    # 过滤数据
    dataset_dict = dataset_dict.filter(
        lambda x: x["label"] is not None and x["text_a"] is not None
    )
    # 构建数据集
    tokenizer = AutoTokenizer.from_pretrained(
        config.PRE_TRAINED_DIR / "bert-base-chinese"
    )

    # 统计长度
    # df = dataset_dict["train"].to_pandas()  # ty:ignore
    # print(df["text_a"].apply(lambda x: len(tokenizer.tokenize(x))).max())  # ty:ignore

    def tokenize(batch):
        tokenized = tokenizer(
            batch["text_a"],
            truncation=True,
            padding="max_length",
            max_length=config.SEQ_LEN,
        )
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
        }

    # 处理text_a
    dataset_dict = dataset_dict.map(tokenize, batched=True, remove_columns=["text_a"])

    # 处理label
    all_labels = dataset_dict["train"].unique("label")  # ty:ignore
    # print(len(all_labels)) #把结果记到config里面
    class_label = ClassLabel(names=all_labels)
    dataset_dict = dataset_dict.cast_column("label", class_label)
    # print(dataset_dict["train"].features)  # ty:ignore
    # print(dataset_dict["train"][:3])  # ty:ignore
    # print(dataset_dict["train"].features['label'].int2str(0))  # 转回来的方法（int2str，str2int）
    # 保存数据集
    dataset_dict["train"].save_to_disk(config.PROCESSED_DATA_DIR / "train")  # ty:ignore
    dataset_dict["test"].save_to_disk(config.PROCESSED_DATA_DIR / "test")  # ty:ignore
    dataset_dict["valid"].save_to_disk(config.PROCESSED_DATA_DIR / "valid")  # ty:ignore
    print("数据处理完成")
