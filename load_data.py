from datasets import load_dataset, Audio

dataset = load_dataset("mastercoder1999/wmms-parquet")
train_dataset = dataset["train"].cast_column("audio", Audio(decode= False))
test_dataset = dataset["test"].cast_column("audio", Audio(decode= False))
