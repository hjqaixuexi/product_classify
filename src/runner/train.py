import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from configuration import config
from model.bert_classifier import ProductClassifier
from preprocess.dataset import DatasetType, get_dataloader


class EarlyStopping:
    def __init__(self, patience=3):
        self.best_loss = float("inf")
        self.counter = 0
        self.patience = patience

    def should_stop(self, avg_loss, model, path):
        if avg_loss < self.best_loss:
            self.counter = 0
            self.best_loss = avg_loss
            torch.save(model.state_dict(), path)
            print("保存最优模型")
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
            else:
                return False


def run_one_epoch(
    model, dataloader, loss_function, device, scaler=None, optimizer=None, is_train=True
):
    total_loss = 0
    if is_train:
        model.train()
    else:
        model.eval()
    with torch.set_grad_enabled(is_train):  # 只有在训练时才更新梯度
        for batch in tqdm(dataloader, desc=("训练" if is_train else "验证")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            label = batch["label"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
                # 前向传播
                ouputs = model(input_ids, attention_mask)
                loss = loss_function(ouputs, label)

            # 反向传播
            if optimizer is not None and scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            total_loss += loss.item()
    return total_loss / len(dataloader)


def train():
    # 选择设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 加载数据
    train_dataloader = get_dataloader()
    valid_dataloader = get_dataloader(DatasetType.VALID)
    # 加载模型
    model = ProductClassifier().to(device)
    # 损失函数
    loss_function = torch.nn.CrossEntropyLoss()
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    # 日志
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))
    # 早停
    early_stopping = EarlyStopping()
    # 梯度缩放器
    scaler = torch.amp.GradScaler(device.type)
    # 检查是否存在checkpoint文件
    checkpoint_path = config.MODELS_DIR / "checkpoint.pt"
    if checkpoint_path.exists():
        print("checkpoint文件存在，开始续训")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        print("加载模型权重成功")
        epoch = checkpoint["epoch"] + 1
        early_stopping.best_loss = checkpoint["best_loss"]
        early_stopping.counter = checkpoint["counter"]
    else:
        print("没有找到checkpoint文件，开始训练")
        epoch = 1
    # 训练
    for epoch in range(epoch, config.EPOCHS + 1):
        print(f"==========Epoch {epoch}==========")
        # 训练一轮
        train_avg_loss = run_one_epoch(
            model, train_dataloader, loss_function, device, scaler, optimizer
        )
        # 验证一轮
        valid_avg_loss = run_one_epoch(
            model,
            valid_dataloader,
            loss_function,
            device,
            is_train=False,
        )
        print(f"Train Loss: {train_avg_loss:4f}")
        print(f"Valid Loss: {valid_avg_loss:4f}")
        writer.add_scalar("Loss/Train", train_avg_loss, epoch)  # 纵轴/横轴
        writer.add_scalar("Loss/Valid", valid_avg_loss, epoch)  # 纵轴/横轴
        if early_stopping.should_stop(
            valid_avg_loss, model, config.MODELS_DIR / "best.pt"
        ):
            print("早停触发，训练结束")
            break
        # 保存checkpoint文件
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_loss": early_stopping.best_loss,
            "counter": early_stopping.counter,
        }
        torch.save(checkpoint, config.MODELS_DIR / "checkpoint.pt")

    writer.close()
