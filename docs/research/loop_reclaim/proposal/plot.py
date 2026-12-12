"""Create the static visualization from the CSV results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
root=Path(__file__).parent
fontnames = [f.name for f in font_manager.fontManager.ttflist]
plt.rcParams['font.family']=next((f for f in ('Hiragino Sans GB','PingFang SC','Microsoft YaHei','Noto Sans CJK SC','Arial Unicode MS') if f in fontnames),'sans-serif')
navy='#192F49';teal='#00786D';orange='#B64625';grey='#56687F';light='#E4E9ED'
fig=plt.figure(figsize=(11,5.3))
fig.text(.05,.906,'固定 16 个位置，浅层验证后改变后 8 个位置的用途',fontsize=20,color=navy)
fig.text(.05,.834,'Huginn 32 次循环    /    左图为概念示例    /    右图为 64 请求单条轨迹的条件回放',fontsize=11,color=grey)
fig.text(.05,.725,'一个请求让出半块给等候中的新请求',fontsize=13,color=navy)
fig.text(.56,.725,'同样让出 2,344 个位置，谁来让更划算？',fontsize=13,color=navy)
a=fig.add_axes([.05,.26,.415,.395]);a.set(xlim=(0,32),ylim=(0,16));a.axis('off')
for x,y,w,h,c,txt in [(0,0,8,16,'#D9E8F9','A\n浅层验证\n1–8'),(8,8,24,8,'#ACCEEE','A  保留前 8 个位置\n循环 9–32，完成验证'),(8,0,24,8,'#A6E2D5','B  用后 8 个位置做预填充\n循环 1–24，保存中间状态')]:
    a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='white',lw=2))
    a.text(x+w/2,y+h/2,txt,color=navy,fontsize=11,ha='center',va='center',linespacing=1.5)
fig.text(.053,.194,'B 还需完成循环 25–32，两个请求各自读取和写入 KV。',size=10,color=grey)
rows={r['selector']:r for r in csv.DictReader((root/'controls.csv').open()) if r['scenario']=='base'}
b=fig.add_axes([.67,.26,.275,.395])
for i,(method,label,c) in enumerate([('random','随机选择',grey),('last','上一轮',grey),('history4','最近四轮',grey),('match','当轮浅层匹配',teal),('oracle','事后最优',grey)]):
    v=float(rows[method]['mean_loss'])
    b.barh([4-i],[v],color=c,height=.55)
    b.text(-36,4-i,label,ha='right',va='center',color=c,size=11)
    b.text(v+23,4-i,f'{v:.1f}',ha='left',va='center',color=c,size=11)
b.set(xlim=(0,1110),ylim=(-.5,4.5)); b.axis('off')
fig.text(.56,.194,'当轮少提交的 token 总数，越少越好。',size=10,color=grey)
fig.add_artist(plt.Line2D([.05,.95],[.14,.14],transform=fig.transFigure,color=light))
fig.text(.05,.06,'按原轨迹固定每轮配额，随机或同分排序取 32 个种子均值。事后最优使用未来结果。未测 GPU 加速或在线延迟。',size=10,color=grey)
fig.savefig(root/'mechanism.png',dpi=156)
