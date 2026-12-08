"""Room classification from RSSI features. Demo signals are synthetic."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, ConfusionMatrixDisplay


def demo():
    rng=np.random.default_rng(42); centers=np.array([[-48,-72,-65,-81],[-73,-48,-70,-64],[-64,-72,-48,-72],[-75,-63,-72,-48]])
    room=np.repeat(np.arange(4),200); signals=centers[room]+rng.normal(0,10,(len(room),4)); df=pd.DataFrame(signals,columns=['rssi_1','rssi_2','rssi_3','rssi_4']); df['room']=['Room '+str(x+1) for x in room]; return df


def run(df,out):
    out.mkdir(parents=True,exist_ok=True); df=df.drop_duplicates().dropna(subset=['room']); X=df.filter(regex='^rssi_').apply(pd.to_numeric,errors='coerce'); y=df.room
    if X.empty: raise ValueError('Expected rssi_ feature columns')
    if 'session' in df:
        train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(X,y,df.session)); a,b,c,d=X.iloc[train],X.iloc[test],y.iloc[train],y.iloc[test]
    else: a,b,c,d=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    models={'random_forest':RandomForestClassifier(n_estimators=150,random_state=42),'gradient_boosting':GradientBoostingClassifier(random_state=42),'svm':SVC(),'knn':KNeighborsClassifier(),'decision_tree':DecisionTreeClassifier(random_state=42),'logistic_regression':LogisticRegression(max_iter=1000)}
    rows=[]
    for name,model in models.items():
        pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),model); pipe.fit(a,c); pred=pipe.predict(b)
        rows.append([name,accuracy_score(d,pred),f1_score(d,pred,average='macro'),f1_score(d,pred,average='weighted')]); report=pd.DataFrame(classification_report(d,pred,output_dict=True,zero_division=0)).T; report.to_csv(out/f'{name}_class_report.csv'); ConfusionMatrixDisplay.from_predictions(d,pred,xticks_rotation=30); plt.tight_layout(); plt.savefig(out/f'{name}_confusion.png'); plt.close()
    results=pd.DataFrame(rows,columns=['model','accuracy','macro_f1','weighted_f1']).sort_values('macro_f1',ascending=False); results.to_csv(out/'metrics.csv',index=False); print(results.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv',type=Path); p.add_argument('--output',type=Path,default=Path('outputs')); a=p.parse_args(); run(pd.read_csv(a.csv) if a.csv else demo(),a.output)
