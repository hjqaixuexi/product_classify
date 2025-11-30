# from preprocess.dataset import DatasetType, get_dataloader
# from runner.train import train
from runner.predict import run_predict

# from runner.evaluate import run_evaluate

# from preprocess.process import process_data

if __name__ == "__main__":
    # train_dataloader = get_dataloader(DatasetType.TRAIN)
    # test_dataloader = get_dataloader(DatasetType.TEST)
    # print(len(train_dataloader))
    # print(len(test_dataloader))

    # for batch in train_dataloader:
    #     print(batch.keys())
    #     break

    # train()

    run_predict()

    # run_evaluate()
