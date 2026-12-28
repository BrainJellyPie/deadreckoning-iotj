"""Tables of the article and the supplementary material as LaTeX tabulars, and further values quoted in the text. usage: tables.py  ->  results/tables/*.tex, results/tables/text_values.json"""
import glob, json, os, re, numpy as np, pandas as pd
from repeats import REPEATED, distinct
D='results/'; S=json.load(open(D+'summary5.json')); X=json.load(open(D+'exactness.json')); G=pd.read_csv(D+'extra/glass.csv'); C=os.environ['DR_CACHE']; A=S['attr']; T={}
f=lambda v,n=3:f'{v:.{n}f}'
def tab(cap,lab,spec,rows,star=False,note=None,size='\\footnotesize',sep=None):
    e='table*' if star else 'table'; s=f'\\begin{{{e}}}[!t]\n\\caption{{{cap}}}\n\\label{{tab:{lab}}}\n\\centering\n{size}\n'
    if sep: s+=f'\\setlength{{\\tabcolsep}}{{{sep}}}\n'
    s+=f'\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n'+'\n'.join(rows)+'\n\\bottomrule\n'
    if note: s+=note+'\n'
    return s+f'\\end{{tabular}}\n\\end{{{e}}}\n'
NM={'proposed':'Dead Reckoning','convcnp':'ConvCNP','convcnp_cause':'ConvCNP + cause output$^{b}$','anp':'ANP','gridtnp':'Grid TNP','gnn':'GNN','GP classifier + gateway filter':'GP classifier + filter','kNN + gateway filter':'$k$NN + filter','smoothing':'Trees + smoothing','average map':'Average map','SVM':'SVM','Outage clusters':'Outage clusters'}
LE=['proposed','convcnp','gridtnp','anp','gnn']; LX=['proposed','convcnp','convcnp_cause','gridtnp','anp','gnn']; NT=['smoothing','GP classifier + gateway filter','kNN + gateway filter','SVM','Outage clusters','average map']; NT=[k for k in NT if k in S['sim']]
rows=[r'& \multicolumn{3}{c}{Simulated outages} & \multicolumn{2}{c}{Measured outages} \\',r'\cmidrule(lr){2-4}\cmidrule(l){5-6}',r'Method & IoU & \shortstack{Arrival\\error$^{a}$} & \shortstack{Distance\\(km)} & IoU & \shortstack{Arrival\\error$^{a}$} \\',r'\midrule']
for q in LX+NT:
    if q==NT[0]: rows.append(r'\midrule')
    b=lambda s:f'\\textbf{{{s}}}' if q=='proposed' else s; km='--' if q=='average map' else (b if S['sim'][q]['km'][0]<=min(S['sim'][x]['km'][0] for x in LX) else str)(f(S['sim'][q]['km'][0],2)); rows.append(f"{NM[q]} & {b(f(S['sim'][q]['iou'][0]))} & {b(f(S['sim'][q]['mae'][0]))} & {km} & {b(f(S['real'][q]['iou'][0]))} & {b(f(S['real'][q]['mae'][0]))} \\\\")
pm=max(S[t][q][m]['p'] for t in ('test_sim','test_real') for q in S[t] if q in LE+NT for m in ('iou','mae')); e=int(np.ceil(np.log10(pm)))
T['ACC']=tab(f"Mean Accuracy for the {S['n']['fires_real']} Test Fires",'accuracy','lccccc',rows,sep='4pt',note=r'\multicolumn{6}{@{}p{8.6cm}@{}}{\scriptsize $^{a}$Share of the elapsed time. $^{b}$Trained for 3000 steps, at which ConvCNP alone reaches an IoU of '+f(S['steps']['3000']['sim']['convcnp']['iou'])+' and '+f(S['steps']['3000']['real']['convcnp']['iou'])+r'. Distance is that between the inferred and the observed perimeter. The upper block is learned, and bold marks the best value of each column. All differences to Dead Reckoning in IoU and arrival error are significant ($p<10^{'+str(e)+r'}$, Wilcoxon signed-rank test).}')
def sc(v): e=int(np.floor(np.log10(v))); return f'${v/10**e:.1f}\\times10^{{{e}}}$'
pv=lambda p:('$<10^{%d}$'%int(np.ceil(np.log10(p))) if p<1e-3 else f(p,3)) if p>0 else '$<10^{-300}$'
rows=[r'Points per piece & \multicolumn{2}{c}{Message to sensor} & \multicolumn{2}{c}{Message to gateway} & \multicolumn{2}{c}{Cause posterior} & \multicolumn{2}{c}{Log evidence} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}',' & median & max & median & max & median & max & median & max \\\\',r'\midrule']
for j in ('1','2','4','8','16'): rows.append(j+' & '+' & '.join(sc(X[w][j][c]) for c in range(4) for w in ('median','max'))+r' \\')
T['EXACT']=tab('Absolute Difference Between the Tree Recursion and Full Enumeration','exact','ccccccccc',rows,sep='4pt',note=r'\multicolumn{9}{@{}l@{}}{\scriptsize Median and maximum over 24 networks.}')
q={}
for s in ('pt','feds','feds_new','medeu','gofer'): d=pd.read_csv(f'{C}/fires/{s}.csv'); q[s]=d[[(s,i) not in REPEATED for i in range(len(d))]].assign(jump=lambda v:v.jump*100)
rg=lambda s,c,n=0:f'{q[s][c].median():.{n}f} ({q[s][c].min():.{n}f}--{q[s][c].max():.{n}f})'
rows=[r'Data set & Fires & Burnt area (km$^2$) & Perimeters & Duration (h) & Largest step (\%) \\',r'\midrule']
for s,n in (('pt','PT-FireSprd'),('feds','FEDS, 2016--2018'),('feds_new','FEDS, 2014--2015'),('medeu',r'FireSpread\_MedEU'),('gofer','GOFER (development)')): rows.append(f"{n} & {len(q[s])} & {rg(s,'km2',0 if s!='medeu' else 1)} & {rg(s,'steps')} & {rg(s,'hours')} & {rg(s,'jump')} \\\\")
MH={s:f'{q[s].hours.median():.0f}~h' for s in q}
T['FIRES']=tab('Selected Fires','fires','lccccc',rows,note=r'\multicolumn{6}{@{}l@{}}{\scriptsize Median and range. The largest step is the largest share of the final area that burnt between two perimeters.}')
ci=lambda b,n=3:f"{f(b[0],n)} [{f(b[1],n)}, {f(b[2],n)}]"
rows=[r'& & \multicolumn{2}{c}{Simulated outages} & \multicolumn{2}{c}{Measured outages} \\',r'\cmidrule(lr){3-4}\cmidrule(l){5-6}',r'Method & Models & IoU & Arrival error & IoU & Arrival error \\',r'\midrule']
for k in LX+NT:
    if k==NT[0]: rows.append(r'\midrule')
    rows.append(f"{NM[k].replace('$^{b}$',' (3000 steps)')} & {S['seeds'][k] if k in LX else '--'} & {ci(S['sim'][k]['iou'])} & {ci(S['sim'][k]['mae'])} & {ci(S['real'][k]['iou'])} & {ci(S['real'][k]['mae'])} \\\\")
T['METRICS']=tab('Accuracy With 95\\% Confidence Intervals','metrics','lccccc',rows,sep='4pt',note=r'\multicolumn{6}{@{}l@{}}{\scriptsize Means over the test fires with bootstrap intervals over fires.}')
SR=(('pt','Portugal'),('feds','Western US, 2016--2018'),('feds_new','Western US, 2014--2015'),('medeu','Mediterranean'))
rows=[r'& \multicolumn{2}{c}{Arrival error (h)} & \multicolumn{2}{c}{Perimeter distance (km)} & Side of the region \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r'Data set & Dead Reckoning & ConvCNP & Dead Reckoning & ConvCNP & (km) \\',r'\midrule']
for s,n in SR: a,b=S['sim_hours_median'][s],S['sim_km_median'][s]; rows.append(f"{n} & {f(a['proposed'],1)} & {f(a['convcnp'],1)} & {f(b['proposed'],2)} & {f(b['convcnp'],2)} & {q[s].side.median()*1.8:.0f} \\\\")
T['UNITS']=tab('Errors in Physical Units','units','lccccc',rows,note=r'\multicolumn{6}{@{}p{13cm}@{}}{\scriptsize Medians over fires with simulated outages, averaged over 60, 120, and 240 sensors and the three times of the map. The last column is the median side of the region for the mean ratio of 1.8 between the region and the fire.}')
AS,AR=S['attr']['sim'],S['attr']['real']; c1=lambda k,d:f"{f(d[k]['ap'])} [{f(d[k]['ci'][0])}, {f(d[k]['ci'][1])}]"
L=[('nets3-proposed','Dead Reckoning'),('nets3-no_supervision','Dead Reckoning without cause labels'),('nets3-no_tree','Learned causes'),('nets3c-convcnp_cause','ConvCNP with cause output'),None,('nets3-convcnp+map','ConvCNP, from the map'),('nets3-gridtnp+map','Grid TNP, from the map'),('nets3-anp+map','ANP, from the map'),('nets3-gnn+map','GNN, from the map'),None,('nets3-convcnp+tree','ConvCNP map and gateway trees'),('nets3-gridtnp+tree','Grid TNP map and gateway trees'),('nets3-anp+tree','ANP map and gateway trees'),('nets3-gnn+tree','GNN map and gateway trees'),None,('smoothing','Trees + smoothing'),('nets3-no_gateway','No gateway groups'),('rule','Heuristic rule'),None,('nets3_long-proposed','Dead Reckoning, 3000 steps'),('nets3_6k-proposed','Dead Reckoning, 6000 steps'),('nets3_long-convcnp+map','ConvCNP, from the map, 3000 steps'),('nets3_6k-convcnp+map','ConvCNP, from the map, 6000 steps')]
rows=[r'& Simulated outages & \multicolumn{3}{c}{Measured outages} \\',r'\cmidrule(lr){2-2}\cmidrule(l){3-5}',r'Method & AP [95\% interval] & AP [95\% interval] & ordinary & shutoffs \\',r'\midrule']
for x in L:
    if x is None: rows.append(r'\midrule'); continue
    k,n=x
    if k not in AS: continue
    rows.append(f"{n} & {c1(k,AS)} & {c1(k,AR) if k in AR else '--'} & {f(AR[k]['ordinary']) if k in AR else '--'} & {f(AR[k]['shutoff']) if k in AR else '--'} \\\\")
T['ATTR']=tab('Average Precision of the Silences Due to Fire','attr','lcccc',rows,size='\\scriptsize',note=rf"\multicolumn{{5}}{{@{{}}p{{13cm}}@{{}}}}{{\scriptsize With simulated outages, {100*AS['share'][0]:.0f}\% of the silent sensors were lost to the fire, {100*AS['share'][1]:.0f}\% to their gateway, and {100*AS['share'][2]:.0f}\% to a device fault. With measured outages, {100*AR['share'][0]:.0f}\% were lost to the fire. Intervals are bootstrap intervals over fires.}}")
AN=[('no_gateway','No gateway groups'),('no_tree','Learned causes'),('no_calibration','Fixed failure rates'),('one_pass','One iteration'),('no_supervision','No cause labels'),('smoothing','Trees + smoothing')]
rows=[r'& \multicolumn{3}{c}{Simulated outages} & \multicolumn{3}{c}{Measured outages} \\',r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',r'Method & IoU & Difference ($p$) & Arrival error & IoU & Difference ($p$) & Arrival error \\',r'\midrule',f"Dead Reckoning & {f(S['sim']['proposed']['iou'][0])} & & {f(S['sim']['proposed']['mae'][0])} & {f(S['real']['proposed']['iou'][0])} & & {f(S['real']['proposed']['mae'][0])} \\\\"]
for k,n in AN:
    if k not in S['sim']: continue
    a,b=S['test_sim'][k]['iou'],S['test_real'][k]['iou']; rows.append(f"{n} & {f(S['sim'][k]['iou'][0])} & ${-a['diff'][0]:+.3f}$ ({pv(a['p'])}) & {f(S['sim'][k]['mae'][0])} & {f(S['real'][k]['iou'][0])} & ${-b['diff'][0]:+.3f}$ ({pv(b['p'])}) & {f(S['real'][k]['mae'][0])} \\\\")
_s=json.load(open(D+'extra/states_test.json')); rows.append(r'\midrule')
_c={w:S['test_'+w]['convcnp']['iou'] for w in ('sim','real')}
rows.append(f"ConvCNP & {f(S['sim']['convcnp']['iou'][0])} & ${-_c['sim']['diff'][0]:+.3f}$ ({pv(_c['sim']['p'])}) & {f(S['sim']['convcnp']['mae'][0])} & {f(S['real']['convcnp']['iou'][0])} & ${-_c['real']['diff'][0]:+.3f}$ ({pv(_c['real']['p'])}) & {f(S['real']['convcnp']['mae'][0])} \\\\")
rows.append(f"ConvCNP without packet times & {f(_s['states sim']['iou'])} & ${_s['states sim']['diff']:+.3f}$ ({pv(_s['states sim']['p'])}) & {f(_s['states sim']['mae'])} & {f(_s['states real']['iou'])} & ${_s['states real']['diff']:+.3f}$ ({pv(_s['states real']['p'])}) & {f(_s['states real']['mae'])} \\\\")
T['ABL']=tab('Changes to the Method','ablation','lcccccc',rows,note=r'\multicolumn{7}{@{}l@{}}{\scriptsize Differences are taken to Dead Reckoning, Wilcoxon signed-rank test over the test fires.}')
pc=lambda v:f'{100*v:.0f}\\%'
NF=len(distinct(pd.read_csv(D+'conditions/nets3-proposed_s0.csv.gz'))[['src','fire']].drop_duplicates())
Q=S['conditions']; NO=Q['nominal']['0.0']; SN=[('out','Power cuts',pc,.3),('fail','Device faults',pc,.12),('shield','Surviving devices',pc,.1),('q','Gateway dependence',pc,1.),('pre','Early cuts',pc,0.),('feeder','Joint cuts',pc,0.),('r','Reporting interval',lambda v:f'{100*v:g}\\%',.004),('lag','Delay between front and silence',lambda v:f'{100*v:.1f}\\%',.008),('gw_per','Sensors per gateway',lambda v:f'{v:.0f}',10),('packets','Lost packets',pc,0.),('ignition','Error of the time since ignition',lambda v:f'${100*v:+.0f}$\\%' if v else '0',0.),('listed','Wrong gateway entries, list as it is',pc,0.),('checked','Wrong gateway entries, list compared with silences',pc,None)]
M4=['proposed','convcnp','gridtnp','anp']; HD=[r'Property & Value & Dead Reckoning & ConvCNP & Grid TNP & ANP & \shortstack{Difference to the best\\baseline [95\% interval]} \\',r'\midrule']; lost=[]; parts={}
for k,n,h,nom in SN:
    L_={float(l):v for l,v in Q[k].items()}; rows=[]
    if nom is not None: L_[nom]=NO
    for i,l in enumerate(sorted(L_)):
        v=L_[l]; m_=max(round(v[m]['iou'],3) for m in M4); b=max(M4,key=lambda m:v[m]['iou']); lost+=[] if b=='proposed' else [(k,l,b)]; q=v['test']['diff']
        rows.append(f"{n if i==0 else ''} & {h(l)}{'$^{a}$' if l==nom else ''} & "+' & '.join(f"\\textbf{{{f(v[m]['iou'])}}}" if round(v[m]['iou'],3)==m_ else f(v[m]['iou']) for m in M4)+rf" & ${q[0]:+.3f}$ [${q[1]:.3f}$, ${q[2]:.3f}$] \\")
    parts[k]=rows
INFO=('packets','listed','checked','ignition'); NT_=r'\multicolumn{7}{@{}l@{}}{\scriptsize $^{a}$Nominal value. '+str(NF)+r' test fires, simulated outages, bootstrap intervals over fires. Bold marks the best value of each row.}'
T['COND']=tab('IoU Under Other Failure Processes','conditions','llccccc',HD+[x for k,*_ in SN if k not in INFO for x in parts[k]],size='\\scriptsize',note=NT_); T['COND2']=tab('IoU Under Imperfect Information','information','llccccc',HD+[x for k,*_ in SN if k in INFO for x in parts[k]],size='\\scriptsize',note=NT_)
rows=[r'Outages & Fires & Dead Reckoning & ConvCNP & Difference & \shortstack{Share of fires with\\higher IoU (\%)} \\',r'\midrule']; W_=S['windows']
for k,n in (('ordinary','Ordinary operation'),('October 14','Shutoff of October 14'),('October 25','Shutoff of October 25')): w=W_[k]; rows.append(f"{n} & {w['n']} & {f(w['proposed'])} & {f(w['convcnp'])} & ${w['diff']:+.3f}$ & {100*w['wins']:.0f} \\\\")
rows.append(r'\midrule')
for k,n in (('pt',f"Portugal ({MH['pt']})"),('feds',f"Western US, 2016--2018 ({MH['feds']})"),('feds_new',f"Western US, 2014--2015, held out ({MH['feds_new']})"),('medeu',f"Mediterranean ({MH['medeu']})")): w=S['real_src'][k]; rows.append(f"{n} & {w['n']} & {f(w['proposed']['iou'][0])} & {f(w['convcnp']['iou'][0])} & ${w['diff']['iou'][0]:+.3f}$ & {100*w['wins']:.0f} \\\\")
T['EVENTS']=tab('IoU With Measured Outages by State of the Network and by Data Set','events','lccccc',rows,note=r'\multicolumn{6}{@{}l@{}}{\scriptsize The median true duration of the fires is given in parentheses.}')
_t=S['test_real']['convcnp']; _z=S['true scale']; MT=dict(proposed=S['real']['proposed'],convcnp=S['real']['convcnp'],diff=_t['iou']['diff'],wins=_t['iou']['wins'],n=_t['iou']['n'],cases=S['n']['cases_real'])
def _q(z,c=None): d=z['diff']; return dict(z,diff=d['iou'] if isinstance(d,dict) else d,cases=z.get('cases',c),n=z.get('n',S['n']['fires_real']))
rows=[r'& & & \multicolumn{4}{c}{IoU} & \multicolumn{2}{c}{Arrival error} \\',r'\cmidrule(lr){4-7}\cmidrule(l){8-9}',r'Test & Fires & Cases & \shortstack{Dead\\Reckoning} & ConvCNP & Difference & \shortstack{Fires with\\gain (\%)} & \shortstack{Dead\\Reckoning} & ConvCNP \\',r'\midrule']
for n,z in (('Main test',MT),('Recent hours treated as unobserved',json.load(open(D+'extra/delay.json'))),('No outages',_q(S['no outages'])),('Silences timed as in the Glass fire',_q(S['link']['all'])),('Training without early and joint cuts',_q(S['plain'],S['n']['cases_real'])),('True size and duration',_q(_z['second'])),('True size and duration, first map only',_q(_z['first']))): d=z['diff']; rows.append(f"{n} & {z['n']} & {z['cases']} & {f(z['proposed']['iou'][0])} & {f(z['convcnp']['iou'][0])} & ${d[0]:+.3f}$ [${d[1]:.3f}$, ${d[2]:.3f}$] & {100*z['wins']:.0f} & {f(z['proposed']['mae'][0])} & {f(z['convcnp']['mae'][0])} \\\\")
T['TESTS']=tab('Main Test and Further Tests With Measured Outages','tests','lcccccccc',rows,size='\\scriptsize',sep='4pt',note=r'\multicolumn{9}{@{}l@{}}{\scriptsize Differences in IoU over fires with 95\% bootstrap intervals. Training without early and joint cuts uses 1000 steps for both methods.}')
RS_=S['resolution']; rows=[r'& & \multicolumn{2}{c}{Distance (km)} & \multicolumn{2}{c}{Distance / spacing} \\',r'\cmidrule(lr){3-4}\cmidrule(l){5-6}',r'Sensors & Spacing (km) & Dead Reckoning & ConvCNP & Dead Reckoning & ConvCNP \\',r'\midrule']
for n in ('60','120','240'): p_,c_=RS_['proposed'][n],RS_['convcnp'][n]; rows.append(f"{n} & {f(p_['spacing'],2)} & {f(p_['km'],2)} & {f(c_['km'],2)} & {f(p_['ratio'],2)} & {f(c_['ratio'],2)} \\\\")
T['SPACING']=tab('Distance Between the Perimeters and Spacing of the Sensors','spacing','cccccc',rows,note=r'\multicolumn{6}{@{}p{12cm}@{}}{\scriptsize Medians over the test fires with simulated outages. The spacing is the side of the region divided by the square root of the number of sensors. The ratio is computed for each fire before the median is taken.}')
rows=[r'& \multicolumn{4}{c}{Scaled fires (main test)} & \multicolumn{4}{c}{True size and duration} \\',r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',r'\shortstack[l]{Sensors\\reached} & Cases & \shortstack{IoU\\DR / CNP} & Difference & \shortstack{Arrival error\\DR / CNP} & Cases & \shortstack{IoU\\DR / CNP} & Difference & \shortstack{Arrival error\\DR / CNP} \\',r'\midrule']
_R=json.load(open(D+'extra/reached_fires.json'))
for i,n in enumerate(('3--6','7--9','10--15','16--30','over 30')):
    o=[n]
    for w in ('scaled','true'): v=_R[w][i]; d=v['diff']; o+=[str(v['n']),f"{f(v['iou'][0])} / {f(v['iou'][1])}",f"${d[0]:+.3f}$ [${d[1]:.3f}$, ${d[2]:.3f}$]",f"{f(v['mae'][0])} / {f(v['mae'][1])}"]
    rows.append(' & '.join(o)+r' \\')
T['REACHED']=tab('Accuracy by the Number of Sensors That the Fire Has Reached','reached','lcccccccc',rows,size='\\scriptsize',sep='4pt',note=r'\multicolumn{9}{@{}l@{}}{\scriptsize DR, Dead Reckoning, CNP, ConvCNP. Measured outages. Means over the fires of a row,} \\ \multicolumn{9}{@{}l@{}}{\scriptsize with 95\% bootstrap intervals for the differences in IoU.}')
E_=S['given']; es=sorted([k for k in E_ if k[0]=='0'],key=float); nm=[('Dead Reckoning',r'\shortstack{Dead\\Reckoning}'),('ConvCNP with cause output',r'\shortstack{ConvCNP with\\cause output}'),('learned causes',r'\shortstack{Learned\\causes}')]; ks=es+[k for k,_ in nm]
rows=[rf"& \multicolumn{{{len(es)}}}{{c}}{{True causes with a share of errors}} & \multicolumn{{3}}{{c}}{{Causes inferred by}} \\",rf"\cmidrule(lr){{2-{len(es)+1}}}\cmidrule(l){{{len(es)+2}-{len(es)+4}}}",'Causes & '+' & '.join([f'{100*float(e):.0f}\\%' for e in es]+[n for _,n in nm])+r' \\',r'\midrule','Wrong causes (\\%) & '+' & '.join(f"{100*E_[k]['wrong']:.0f}" for k in ks)+r' \\','IoU & '+' & '.join(f(E_[k]['iou'][0]) for k in ks)+r' \\','Arrival error & '+' & '.join(f(E_[k]['mae'][0]) for k in ks)+r' \\']
T['GIVEN']=tab('Accuracy of the Maps That One Model Draws From Different Causes','given','l'+'c'*len(ks),rows,sep='4pt',note=rf"\multicolumn{{{len(ks)+1}}}{{@{{}}l@{{}}}}{{\scriptsize {S['n']['fires_real']} test fires, simulated outages, 120 sensors. The share of wrong causes is the mean over the cases.}}")
Y=S['perimeter']; rows=[r'& \multicolumn{3}{c}{Simulated outages} & \multicolumn{3}{c}{Measured outages} \\',r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',r'Age of the perimeter, share of the elapsed time & 50\% & 30\% & 15\% & 50\% & 30\% & 15\% \\',r'\midrule']
P0=S['glass_extra']['prior only']; _w=[(w,a) for w in ('main','background') for a in ('0.5','0.7','0.85')]
_r=[('Perimeter alone',[Y[w]['perimeter'][a][0] for w,a in _w]),('With the mean of the simulated fires, no sensors',[P0[f'{w} {a}'] for w,a in _w]),('With ConvCNP',[Y[w]['convcnp'][a][0] for w,a in _w]),('With Dead Reckoning',[Y[w]['proposed'][a][0] for w,a in _w])]; _m=[max(round(v[i],3) for _,v in _r) for i in range(6)]
for n,v in _r: rows.append(n+' & '+' & '.join(f'\\textbf{{{f(x)}}}' if round(x,3)==_m[i] else f(x) for i,x in enumerate(v))+r' \\')
T['PERIM']=tab('IoU of an Older Perimeter Alone and Combined With the Silences','perimeter','lcccccc',rows,note=r'\multicolumn{7}{@{}l@{}}{\scriptsize Means over the test fires and over three models per method. Bold marks the best value of each column.}')
Z=S['assoc']; rows=[r'& \multicolumn{3}{c}{IoU} & \multicolumn{3}{c}{Arrival error} \\',r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',r'Method & known & location & recovered & known & location & recovered \\',r'\midrule']
for k in LE: rows.append(NM[k]+' & '+' & '.join(f(Z[k][w][m][0]) for m in('iou','mae') for w in('known','location','recovered'))+r' \\')
T['UNK']=tab('Known and Unknown Gateways With Simulated Outages','unknown','lcccccc',rows,note=r'\multicolumn{7}{@{}p{12cm}@{}}{\scriptsize '+str(NF)+r' test fires, 120 sensors. Location, groups of ten sensors by position with $k$-means. Recovered, groups from coinciding silences with the radius selected with the development fires.}')
H=(12,18,24,30,36,48,60,72); G['net']=G.seed; rows=[r'& \multicolumn{8}{c}{Hours after ignition} & Mean, & Models, \\',r'\cmidrule(lr){2-9}','Method & '+' & '.join(map(str,H))+r' & 24--72~h & 24--72~h \\',r'\midrule']
for k,n in [(k,NM[k]) for k in LE]+[('proposed_3k','Dead Reckoning, 3000 steps'),('convcnp_3k','ConvCNP, 3000 steps'),('proposed_6k','Dead Reckoning, 6000 steps'),('convcnp_6k','ConvCNP, 6000 steps')]:
    if k=='proposed_3k': rows.append(r'\midrule')
    a=G[G.method==k]; z=a[a.t>=24]; w=z.groupby('seed').iou.mean(); rows.append(n+' & '+' & '.join(f(a[a.t==h].iou.mean()) for h in H)+f" & {f(z.iou.mean())} & {f(w.min())}--{f(w.max())} \\\\" if len(w)>1 else n+' & '+' & '.join(f(a[a.t==h].iou.mean()) for h in H)+f" & {f(z.iou.mean())} & -- \\\\")
rows.append(r'\midrule')
for k,n in (('Outage clusters','Outage clusters'),('SVM','SVM'),('smoothing','Trees + smoothing'),('kNN + gateway filter','$k$NN + filter'),('GP classifier + gateway filter','GP classifier + filter')): v=S['glass_plain'][k]; rows.append(n+' & '+' & '.join(f(v[str(h)]) for h in H)+f" & {f(np.mean([v[str(h)] for h in H if h>=24]))} & -- \\\\")
v=S['glass_extra']['naive']; rows.append('All silences as fire & '+' & '.join(f(v[str(h)]) for h in H)+f" & {f(np.mean([v[str(h)] for h in H if h>=24]))} & -- \\\\")
import pickle; LG,_=pickle.load(open(C+'/glass5.pkl','rb')); ins=[int((l[2][l[0]['p'][:,0].astype(int),l[0]['p'][:,1].astype(int)]<=1).sum()) for l in LG]; rows+= [r'\midrule','Sensors inside the burnt area & '+' & '.join(map(str,ins))+r' & & \\']
T['GLASS']=tab('IoU for the Glass Fire','glass','lcccccccccc',rows,sep='4pt',size='\\scriptsize',note=r'\multicolumn{11}{@{}l@{}}{\scriptsize Means over the trained models. The last column gives the range of the mean over these models. All perimeters are hourly GOFER perimeters.}')
rows=[r'& \multicolumn{3}{c}{Simulated outages} & \multicolumn{3}{c}{Measured outages} \\',r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',r'Steps & Dead Reckoning & ConvCNP & Difference ($p$) & Dead Reckoning & ConvCNP & Difference ($p$) \\',r'\midrule']
for m,h in (('iou','IoU'),('mae','Arrival error')):
    rows.append(rf'\multicolumn{{7}}{{@{{}}l}}{{\textit{{{h}}}}} \\')
    for n in ('1500','3000','6000'):
        o=[n]
        for w in ('sim','real'): b=S['steps'][n][w]; o+=[f(b['proposed'][m]),f(b['convcnp'][m]),f"${b['test'][m]['diff'][0]:+.3f}$ ({pv(b['test'][m]['p'])})"]
        rows.append(' & '.join(o)+r' \\')
T['STEPS']=tab('Length of Training','steps','lcccccc',rows,note=r'\multicolumn{7}{@{}l@{}}{\scriptsize One model per method and length, Wilcoxon signed-rank test over the test fires.}')
NAMES=dict(ACC='II_accuracy',EXACT='S2_exact',FIRES='I_S5_fires',METRICS='S6_metrics',EVENTS='S7_events',TESTS='S8_tests',UNITS='S9_units',SPACING='S10_spacing',REACHED='S11_reached',ATTR='S12_attribution',ABL='S13_ablation',GIVEN='S14_given',STEPS='S15_steps',PERIM='S16_perimeter',COND='S17_conditions',COND2='S18_information',UNK='S19_unknown',GLASS='S20_glass')
os.makedirs(D+'tables',exist_ok=True); assert set(NAMES)==set(T)
for k,n in NAMES.items(): open(f'{D}tables/{n}.tex','w').write(T[k])
sd=distinct(pd.concat([pd.read_csv(x) for x in glob.glob(D+'background/background__nets3-*.gz')])); sd=sd[sd.selected]; e=lambda k:sd[sd.method==k].groupby(['seed','src','fire']).iou.mean().groupby('seed').mean().tolist(); boot0=lambda w:np.array(A[w]['nets3-proposed']['boot0'])-np.array(A[w]['nets3c-convcnp_cause']['boot0'])
def ap_lead(w): m=A[w]['nets3-proposed']['ap']-A[w]['nets3c-convcnp_cause']['ap']; z=boot0(w); z=z-z.mean()+m; return [float(m),float(np.percentile(z,2.5)),float(np.percentile(z,97.5))]
W=S['windows']; Q=S['glass_extra']['causes']['24']
json.dump({'IoU of the single models, measured outages':{'Dead Reckoning':e('proposed'),'ConvCNP':e('convcnp')},'Dead Reckoning after 1500 steps against ConvCNP after 6000 steps, measured outages':S['short_vs_long_real'],'lead in average precision over ConvCNP with cause output, resampled over fires':{'simulated':ap_lead('sim'),'measured':ap_lead('real')},'the same, resampled over days and shutoffs':json.load(open(D+'extra/attribution_days.json')),
 'AUC, gateways lost to the front or an early cut against unrelated cuts':float(np.mean([x[0] for x in S['gate']['sim']['nets3-proposed']])),'mean calibration error, simulated outages':S['attr']['sim']['ece'],'mean calibration error of the fire, measured outages':S['real_reliability']['ece'],'lead in IoU, resampled over days and shutoffs':[W['all']['diff'],*W['window bootstrap']],'days and shutoffs with a positive lead':[sum(v>0 for v in W['day differences'].values()),W['clusters']],
 'share of silences due to a lost gateway recognized, share of the others attributed correctly':{'trees with smoothing':S['smoothing causes']['smoothing'],'Dead Reckoning':S['smoothing causes']['nets3-proposed_s0']},'Glass fire after 24 h, silences and most probable causes':Q,'IoU with the timing of the Glass fire':S['link']['other'],'recent hours without a report treated as unobserved':json.load(open(D+'extra/delay.json'))},open(D+'tables/text_values.json','w'),indent=1)
print('written',len(NAMES),'tables')
