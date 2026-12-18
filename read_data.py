# exploring the dataset by exploring what kind of information one sample holds
from load_data import dataset
import soundfile 
from datasets import Audio
import io

train_dataset = dataset["train"].cast_column("audio", Audio(decode= False))
test_dataset = dataset["test"].cast_column("audio", Audio(decode= False))

sample = train_dataset[0]
print(sample.keys()) # dict_keys(['audio', 'species', 'label'])
print(sample["audio"].keys(), sample["species"], sample["label"]) #  dict_keys(['bytes', 'path']) Spinner_Dolphin 26
print(len(sample["audio"]["bytes"])) # 487468

sound, sampling_rate = soundfile.read(io.BytesIO(sample["audio"]["bytes"]))
print(sampling_rate, sound.shape) # 80000 (243712,)

sample_audio_duration = sound.shape[0] / sampling_rate
print(sample_audio_duration, sound.min(), sound.max()) # 3.0464 -0.23095703125 0.259765625

