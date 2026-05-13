import numpy as np
import pandas as pd
import pickle
import os
from scipy import signal
from scipy.signal import butter, filtfilt, savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')


class WesadProcessor:

    def __init__(self, data_path=r"D:\WESAD_Multimodal_Emotion_Recognition-main\1\WESAD"):

        self.data_path = data_path

        self.fs = {
            'wrist': {'bvp':64,'eda':4,'temp':4,'acc':32},
            'target':{'bvp':100,'eda':4,'temp':1,'acc':100}
        }

        self.feature_names = [
            'HRV_MEANNN',
            'EDA_TONIC_MEAN',
            'EDA_PEAKS',
            'TEMP_MEAN',
            'TEMP_SLOPE',
            'ACC_MAG_MEAN',
            'ACC_MAG_STD',
            'ACC_MAG_POWER',
            'HR_MEAN',
            'EDA_PHASIC_MEAN'
        ]


    def load_subject_data(self, subject_id):

        possible_paths = [
            os.path.join(self.data_path,f'S{subject_id}',f'S{subject_id}.pkl'),
            os.path.join(self.data_path,f's{subject_id}',f's{subject_id}.pkl')
        ]

        for pkl_path in possible_paths:
            if os.path.exists(pkl_path):
                with open(pkl_path,'rb') as f:
                    data = pickle.load(f,encoding='latin1')
                return data

        raise FileNotFoundError


    def extract_wrist_data(self,data):

        wrist_data=data['signal']['wrist']

        return{
            'bvp':wrist_data['BVP'].flatten(),
            'eda':wrist_data['EDA'].flatten(),
            'temp':wrist_data['TEMP'].flatten(),
            'acc':wrist_data['ACC'],
            'labels':data['label'].flatten()
        }


    def apply_paper_preprocessing(self,wrist_data):

        bvp_raw=wrist_data['bvp']
        eda_raw=wrist_data['eda']
        temp_raw=wrist_data['temp']
        acc_raw=wrist_data['acc']
        labels=wrist_data['labels']

        b,a=butter(3,[0.7,3.7],btype='bandpass',fs=self.fs['wrist']['bvp'])
        bvp_filtered=filtfilt(b,a,bvp_raw)

        b,a=butter(6,0.4,btype='low',fs=self.fs['wrist']['eda'])
        eda_filtered=filtfilt(b,a,eda_raw)

        temp_filtered=savgol_filter(temp_raw,11,3) if len(temp_raw)>=11 else temp_raw

        fir=signal.firwin(4,0.4,fs=self.fs['wrist']['acc'])

        acc_x=signal.lfilter(fir,1,acc_raw[:,0])
        acc_y=signal.lfilter(fir,1,acc_raw[:,1])
        acc_z=signal.lfilter(fir,1,acc_raw[:,2])

        duration=len(bvp_filtered)/self.fs['wrist']['bvp']

        target_length=int(duration*self.fs['target']['bvp'])

        bvp_resampled=signal.resample(bvp_filtered,target_length)

        eda_resampled=signal.resample(eda_filtered,int(duration*4))
        temp_resampled=signal.resample(temp_filtered,int(duration*1))

        acc_x_resampled=signal.resample(acc_x,target_length)
        acc_y_resampled=signal.resample(acc_y,target_length)
        acc_z_resampled=signal.resample(acc_z,target_length)

        self.current_labels=labels
        self.current_bvp_length=len(bvp_resampled)

        return{
            'bvp':bvp_resampled,
            'eda':eda_resampled,
            'temp':temp_resampled,
            'acc_x':acc_x_resampled,
            'acc_y':acc_y_resampled,
            'acc_z':acc_z_resampled
        }


    def extract_esp32_features(self,signals,window_sec=30,overlap=0.5):

        bvp=signals['bvp']
        eda=signals['eda']
        temp=signals['temp']
        acc_x=signals['acc_x']
        acc_y=signals['acc_y']
        acc_z=signals['acc_z']

        fs=self.fs['target']['bvp']

        win=window_sec*fs
        step=int(win*(1-overlap))

        features=[]
        labels=[]

        for start in range(0,len(bvp)-win,step):

            end=start+win

            bvp_w=bvp[start:end]

            eda_w=eda[start//25:end//25]
            temp_w=temp[start//100:end//100]

            acc_x_w=acc_x[start:end]
            acc_y_w=acc_y[start:end]
            acc_z_w=acc_z[start:end]

            f=self._extract_window_features(bvp_w,eda_w,temp_w,acc_x_w,acc_y_w,acc_z_w)

            if f is None:
                continue

            label=self._get_window_label(start,end)

            if label is None:
                continue

            features.append(f)
            labels.append(label)

        return np.array(features),np.array(labels)


    def _extract_window_features(self,bvp,eda,temp,acc_x,acc_y,acc_z):

        if len(bvp)<100:
            return None

        f=np.zeros(10)

        peaks,_=signal.find_peaks(bvp,distance=20)

        if len(peaks)>=2:

            rr=np.diff(peaks)*1000/100

            rr=rr[(rr>300)&(rr<2000)]

            if len(rr)>0:
                f[0]=np.mean(rr)

        f[1]=np.mean(eda)

        p,_=signal.find_peaks(eda)

        f[2]=len(p)

        f[3]=np.mean(temp)

        if len(temp)>=2:
            f[4]=np.polyfit(np.arange(len(temp)),temp,1)[0]

        acc_mag=np.sqrt(acc_x**2+acc_y**2+acc_z**2)

        f[5]=np.mean(acc_mag)
        f[6]=np.std(acc_mag)
        f[7]=np.mean(acc_mag**2)

        if len(peaks)>=2:

            hr=60/(np.diff(peaks)/100)

            hr=hr[(hr>40)&(hr<200)]

            if len(hr)>0:
                f[8]=np.mean(hr)

        f[9]=np.mean(np.abs(eda-np.mean(eda)))

        return f


    def _get_window_label(self,start,end):

        ratio=len(self.current_labels)/self.current_bvp_length

        s=int(start*ratio)
        e=int(end*ratio)

        labels=self.current_labels[s:e]

        valid=labels[(labels==1)|(labels==2)]

        if len(valid)==0:
            return None

        from collections import Counter

        label=Counter(valid).most_common(1)[0][0]

        return 0 if label==1 else 1



class LogisticModelTrainer:

    def __init__(self):

        self.model=LogisticRegression(max_iter=1000)
        self.scaler=StandardScaler()
        self.processor=WesadProcessor()


    def prepare_training_data(self,subjects=range(2,18)):

        X=[]
        y=[]
        groups=[]

        for s in subjects:

            try:

                data=self.processor.load_subject_data(s)

                wrist=self.processor.extract_wrist_data(data)

                signals=self.processor.apply_paper_preprocessing(wrist)

                feats,labels=self.processor.extract_esp32_features(signals)

                if len(feats)==0:
                    continue

                X.append(feats)
                y.append(labels)

                groups.extend([s]*len(feats))

            except:
                continue

        X=np.vstack(X)
        y=np.concatenate(y)
        groups=np.array(groups)

        return X,y,groups


    def train_and_evaluate(self):

        X,y,groups=self.prepare_training_data()

        X=self.scaler.fit_transform(X)

        logo=LeaveOneGroupOut()

        acc=[]
        f1=[]

        for train,test in logo.split(X,y,groups):

            model=LogisticRegression(max_iter=1000)

            model.fit(X[train],y[train])

            pred=model.predict(X[test])

            acc.append(accuracy_score(y[test],pred))
            f1.append(f1_score(y[test],pred))

        print("Accuracy:",np.mean(acc))
        print("F1:",np.mean(f1))

        self.model.fit(X,y)

        return self.model,self.scaler


    def save_model_for_esp32(self,model,scaler,path="lr_model.bin"):

        w=model.coef_.flatten()
        b=model.intercept_[0]

        mean=scaler.mean_
        std=scaler.scale_

        with open(path,"wb") as f:

            f.write(w.astype(np.float32).tobytes())
            f.write(np.array([b],dtype=np.float32).tobytes())
            f.write(mean.astype(np.float32).tobytes())
            f.write(std.astype(np.float32).tobytes())

        print("Model saved:",path)



def main():

    print("Training Logistic Regression Model")

    trainer=LogisticModelTrainer()

    model,scaler=trainer.train_and_evaluate()

    trainer.save_model_for_esp32(model,scaler)


if __name__=="__main__":

    main()