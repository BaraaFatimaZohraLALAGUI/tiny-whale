import io
import hashlib
import numpy as np
import soundfile
import torch
import torchaudio
import csv

def _sample_metadata(i, sample):
    info = {}
    audio_bytes = sample["audio"]["bytes"]
  
    with soundfile.SoundFile(io.BytesIO(audio_bytes)) as f:
        sound = f.read(dtype="float32")   
        if sound.size <= 0:
            return None
        info["index"] = i
        info["file_path"] = sample["audio"].get("path")
        info["byte_size"] = len(audio_bytes)
        info["md5"] = hashlib.md5(audio_bytes).hexdigest()  
        info["species"] = sample["species"]
        info["label"] = sample["label"]
        info["format"] = f.format         
        info["subtype"] = f.subtype        
        info["sampling_rate"] = f.samplerate
        info["num_channels"] = f.channels
        info["num_frames"] = f.frames
        info["sound_duration"] = f.frames / f.samplerate
        info["has_nan_or_inf"] = bool(not np.isfinite(sound).all())
        info["sound_min"] = float(sound.min())
        info["sound_max"] = float(sound.max())
        info["peak"] = float(np.abs(sound).max())
        info["peak_dbfs"] = float(20 * np.log10(max(info["peak"], 1e-12)))
        info["RMS"] = float(np.sqrt(np.mean(np.square(sound, dtype=np.float64))))
        info["dc_offset"] = float(np.mean(sound))
        info["clipped_ratio"] = float(np.mean(np.abs(sound) >= 0.999))
        info["silence_ratio"] = float(np.mean(np.abs(sound) < 1e-4))
        info["channel_rms"] = ([float(np.sqrt(np.mean(np.square(sound[:, c], dtype=np.float64)))) for c in range(info["num_channels"])]
                                if info['num_channels'] > 1 else None)

    return info

def metadata_csv(file, dataset):
    with open(file, mode='w', newline= '', encoding='utf-8') as f:
        writer = None
        for i in range(dataset.num_rows):
            infos = _sample_metadata(i, dataset[i])
            if infos is None:
                continue
            if writer == None:
                writer =  csv.DictWriter(f, fieldnames=infos.keys())
                writer.writeheader()
            writer.writerow(infos)

DEVICE = torch.device('cpu')
HANN_WINDOW = torch.hann_window(1024, device=DEVICE)
SAMPLING_RATE_NORM = 16000
DURATION_NORM = 5.0
SAMPLES_NORM = int(SAMPLING_RATE_NORM * DURATION_NORM)

def _compute_STFT(sample, window = HANN_WINDOW, sr = SAMPLING_RATE_NORM, samples=SAMPLES_NORM): # short term fourrier transform of the audio: for frequency/time info to be used as a data representation
    sound, sampling_rate = soundfile.read(io.BytesIO(sample["audio"]["bytes"]), dtype = 'float32')
    waveform = torch.from_numpy(sound).to(DEVICE)
    windows = []
    if waveform.ndim > 1:
        waveform = waveform.mean(dim=-1)
    if sampling_rate != sr:
        waveform = torchaudio.functional.resample(waveform, orig_freq= sampling_rate, new_freq=sr)
    if waveform.numel() < samples:
        waveform = torch.nn.functional.pad(waveform, (0, samples-waveform.numel()))
        windows = [waveform]
    else: 
        starts = range(0, max(waveform.numel()-samples, 0)+1, samples)
        windows = [waveform[s:s+samples] for s in starts]
    
    stft = torch.stack([torch.stft(w, n_fft=1024, hop_length=256, window=window, return_complex=True) for w in windows])
    return stft.abs()

def build_features(dataset):
    X, y = [], []
    for i in range(dataset.num_rows):
        sample = dataset[i]
        magnitude = _compute_STFT(sample)
        X.append(torch.log(magnitude+1e-7))
        y+= [sample['label']]*magnitude.shape[0]
    return torch.cat(X), torch.tensor(y)
        
