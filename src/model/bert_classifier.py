from torch import nn
from transformers import AutoModel

from configuration import config


class ProductClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            config.PRE_TRAINED_DIR / "bert-base-chinese"
        )
        self.linear = nn.Linear(
            in_features=self.bert.config.hidden_size, out_features=config.NUM_CLASSES
        )

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = output.last_hidden_state
        cls_output = last_hidden[:, 0, :]
        return self.linear(cls_output)
