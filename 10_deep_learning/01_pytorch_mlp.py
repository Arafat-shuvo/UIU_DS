"""PyTorch MLP for tabular binary classification."""
import random,numpy as np,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,accuracy_score
SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
X,y=make_classification(n_samples=3000,n_features=20,n_informative=12,n_redundant=4,weights=[.65,.35],random_state=SEED)
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
scaler=StandardScaler().fit(Xt); Xt=scaler.transform(Xt).astype("float32"); Xs=scaler.transform(Xs).astype("float32")
loader=DataLoader(TensorDataset(torch.tensor(Xt),torch.tensor(yt,dtype=torch.float32)),batch_size=64,shuffle=True)
class MLP(nn.Module):
 def __init__(self,n):
  super().__init__(); self.net=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
 def forward(self,x): return self.net(x).squeeze(1)
model=MLP(Xt.shape[1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4); loss_fn=nn.BCEWithLogitsLoss()
for epoch in range(30):
 model.train(); losses=[]
 for xb,yb in loader:
  xb,yb=xb.to(device),yb.to(device); opt.zero_grad(set_to_none=True)
  loss=loss_fn(model(xb),yb); loss.backward(); opt.step(); losses.append(loss.item())
 if (epoch+1)%5==0: print(epoch+1,float(np.mean(losses)))
model.eval()
with torch.no_grad(): prob=torch.sigmoid(model(torch.tensor(Xs).to(device))).cpu().numpy()
print("Accuracy",accuracy_score(ys,prob>=.5),"ROC-AUC",roc_auc_score(ys,prob))
torch.save(model.state_dict(),"tabular_mlp.pt")
