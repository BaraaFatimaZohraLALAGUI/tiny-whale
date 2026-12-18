# tiny-whale
exploring bioacoustic computing: A classification model for mammals in the marine life
- I use data that is publically available in hugging face (Watkins Marine Mammal Sound dataset)
- first I save the metadata about each audio file there's in the dataset, such as sampling rate, number of channels, suration, root mean square .. etc
- I then calculate the short term fourrier transform for each sample to get information about frequency/time information specifically the magnitude 
- I build a cnn model for classification: train on the data using contrastive learning, infere on the test set 
- train perch v2 model from bacpipe library: infere on the test set 
- compare the 2 results write a report about this small benchmark 
