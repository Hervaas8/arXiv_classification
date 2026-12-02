"""Regenera figuras vectoriales y tablas usando únicamente los CSV del proyecto."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter

P=Path(__file__).resolve().parents[1];D=P/'data';F=P/'figures';T=P/'tables'
C={'blue':'#294C68','teal':'#287C82','orange':'#B6743B','gray':'#758391','light':'#EAF0F3','dark':'#18344D'}
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8A949C','axes.linewidth':.7,'grid.linewidth':.5,'grid.alpha':.28,'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':140,'savefig.dpi':200,'text.color':C['dark'],'axes.labelcolor':C['dark'],'xtick.color':C['dark'],'ytick.color':C['dark']})
fmt=FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',','))
def csv(n):return pd.read_csv(D/n)
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08,metadata={'Creator':'Elaboración propia'} if ext=='pdf' else None)
 plt.close(fig)
def clean(ax,axis='x'):
 ax.grid(axis=axis);ax.set_axisbelow(True)
 if axis=='x':ax.xaxis.set_major_formatter(fmt)
 else:ax.yaxis.set_major_formatter(fmt)
def box(ax,x,y,w,h,text,face=None):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.022',linewidth=.85,edgecolor=C['blue'],facecolor=face or C['light']))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10,linespacing=1.35)
def arrow(ax,x1,y1,x2,y2):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,linewidth=.9,color=C['blue']))
# Flujo del protocolo; las cifras son los registros efectivamente utilizados.
fig,ax=plt.subplots(figsize=(6.5,3.45));ax.set(xlim=(-.015,1.015),ylim=(0,1));ax.axis('off')
box(ax,.015,.59,.205,.26,'Datos etiquetados\n43.555 registros');box(ax,.28,.59,.23,.26,'Grupos de textos\n+ estratificación')
arrow(ax,.22,.72,.28,.72)
for y,text in [(.73,'Train: 30.507 → 22.790'),(.44,'Validación: 6.513'),(.15,'Holdout: 6.535')]:
 box(ax,.60,y,.375,.19,text);arrow(ax,.51,.72,.60,y+.095)
ax.text(.015,.39,'Selección y decisión',fontweight='bold',fontsize=10)
ax.text(.015,.28,'Train → pesos del modelo',fontsize=10)
ax.text(.015,.18,'Validación → checkpoint y umbrales',fontsize=10)
ax.text(.015,.08,'Holdout → evaluación descriptiva',fontsize=10)
save(fig,'01_protocolo')
# Soporte de clases y cardinalidad, ambos calculados sobre train efectivo.
s=csv('label_support.csv').sort_values('train_effective',ascending=True);card=csv('cardinality.csv')
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.5,5.7),gridspec_kw={'width_ratios':[1.5,1]})
ax.barh(s.label,s.train_effective,color=C['blue'],height=.7);ax.set_xscale('log');ax.set_xlabel('Ejemplos positivos (escala logarítmica)');ax.tick_params(axis='y',labelsize=8.3);ax.grid(axis='x',which='major',alpha=.25);ax.set_title('(a) Soporte por categoría',loc='left',fontsize=11,pad=10)
bx.bar(card.labels_per_record,card.records,color=C['teal'],width=.7);bx.set_xlabel('Etiquetas por registro');bx.set_ylabel('Número de registros');bx.set_xticks(card.labels_per_record);clean(bx,'y');bx.set_title('(b) Cardinalidad',loc='left',fontsize=11,pad=10)
fig.tight_layout(w_pad=2);save(fig,'02_desbalance')
# Truncamiento: no se inventa una distribución completa a partir de percentiles.
tok=json.loads((D/'token_audit.json').read_text())['rows'];fig,ax=plt.subplots(figsize=(6.3,2.65));v=[r['truncated_pct'] for r in tok]
bars=ax.barh(['128 tokens','256 tokens','512 tokens'],v,color=[C['orange'],C['blue'],C['teal']],height=.55);ax.invert_yaxis();ax.set_xlim(0,110);ax.set_xlabel('Entradas que exceden el límite (%)');clean(ax)
for b,x in zip(bars,v):ax.text(x+1.4,b.get_y()+b.get_height()/2,f'{x:.1f} %'.replace('.',','),va='center')
ax.text(.98,.1,'Muestra: 3.000 registros\nMediana: 243 · P95: 354',transform=ax.transAxes,ha='right',fontsize=9)
fig.tight_layout();save(fig,'03_truncamiento')
# Encoders: error = desviación estándar muestral de dos semillas, no intervalo de confianza.
e=csv('encoders.csv').sort_values('f1');fig,ax=plt.subplots(figsize=(6.4,2.9));colors=[C['teal'] if n in ['SciBERT','SPECTER2'] else C['blue'] for n in e.model]
ax.barh(e.model,e.f1,xerr=e['std'],color=colors,height=.59,error_kw={'elinewidth':.9,'capsize':3,'ecolor':C['dark']});ax.set_xlim(0,.435);ax.set_xlabel('F1 macro en validación (media ± DE, dos semillas)');clean(ax)
for i,(_,r) in enumerate(e.iterrows()):ax.text(r.f1+r['std']+.006,i,f'{r.f1:.4f}'.replace('.',','),va='center',fontsize=9)
fig.tight_layout();save(fig,'04_encoders')
# Ablaciones emparejadas de SciBERT.
a=csv('scibert_ablations.csv').set_index('variant');names={'cls_last4':'CLS de las últimas 4 capas','mean_llrd095':'Media + LR por capas','keywords':'Keywords sintéticas','mlm1':'MLM adicional (1 época)','llrd095':'LR por capas (0,95)','mean':'Media de tokens','mlm3':'MLM adicional (3 épocas)','abstract':'Solo resumen'}
sel=a.loc[list(names)].copy();sel['delta']=sel.f1-a.loc['reference','f1'];sel=sel.sort_values('delta')
fig,ax=plt.subplots(figsize=(6.4,3.35));ax.barh([names[n] for n in sel.index],100*sel.delta,color=C['blue'],height=.6);ax.axvline(0,color=C['dark'],linewidth=.8);ax.set_xlim(-3.3,.2);ax.set_xlabel('Cambio en F1 macro (puntos porcentuales)');clean(ax)
for i,v in enumerate(100*sel.delta):ax.text(v-.06,i,f'{v:+.2f}'.replace('.',','),ha='right',va='center',fontsize=9)
fig.tight_layout();save(fig,'05_ablaciones')
# Métodos de umbral, mismos dos modelos SciBERT individuales.
th=csv('threshold_methods.csv').set_index('method').loc[['global','per_label','shrink_0.5']];fig,ax=plt.subplots(figsize=(6.3,2.9));x=np.arange(3);w=.34
ax.bar(x-w/2,th.validation_f1,w,label='Ajuste y medida en validación',color=C['blue']);ax.bar(x+w/2,th.crossfit_f1,w,label='Ajuste cruzado por grupos',color=C['teal']);ax.set_xticks(x,['Global','Por categoría','Suavizado al 50 %']);ax.set_ylim(0,.45);ax.set_ylabel('F1 macro medio');ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),frameon=False,fontsize=8.5);clean(ax,'y')
for j,col in enumerate(['validation_f1','crossfit_f1']):
 for i,v in enumerate(th[col]):ax.text(i+(-w/2 if j==0 else w/2),v+.005,f'{v:.3f}'.replace('.',','),ha='center',fontsize=8)
fig.tight_layout();save(fig,'06_umbrales')
# Diagrama genérico de una proyección LoRA y su uso en clasificación.
fig,ax=plt.subplots(figsize=(6.5,2.7));ax.set(xlim=(-.015,1.015),ylim=(0,1));ax.axis('off')
box(ax,.01,.38,.14,.22,'Entrada $h$');box(ax,.27,.63,.29,.23,'$W_0 h$\nPesos congelados');box(ax,.27,.12,.29,.27,'$\\frac{\\alpha}{r}BAh$\nAdaptadores entrenables',face='#E1EFED')
arrow(ax,.15,.49,.27,.74);arrow(ax,.15,.49,.27,.255);ax.text(.65,.50,'+',ha='center',va='center',fontsize=22)
arrow(ax,.56,.74,.63,.54);arrow(ax,.56,.255,.63,.46);box(ax,.75,.37,.23,.25,'Salida de la\nproyección');arrow(ax,.68,.49,.75,.49)
fig.tight_layout();save(fig,'07_lora')
# Mejores individuos seleccionados: no son los cuatro miembros exactos del ensemble.
qi=csv('qwen_individuals.csv');q4=qi[qi.variant.str.contains('4b',case=False)&~qi.variant.str.contains('8b',case=False)].sort_values('validation_f1').iloc[-1];q8=qi[qi.variant.str.contains('8b',case=False)].sort_values('validation_f1').iloc[-1];qm=json.loads((D/'qwen_selected_metrics.json').read_text())
fig,ax=plt.subplots(figsize=(6.3,2.9));labs=['Qwen 4B individual','Qwen 8B individual','Ensemble Qwen 4B + 8B'];vals=[q4.validation_f1,q8.validation_f1,qm['validation']['f1']]
ax.barh(labs,vals,color=[C['blue'],C['blue'],C['teal']],height=.56);ax.invert_yaxis();ax.set_xlim(0,.47);clean(ax);ax.set_xlabel('F1 macro en validación')
for i,v in enumerate(vals):ax.text(v+.006,i,f'{v:.4f}'.replace('.',','),va='center')
fig.tight_layout();save(fig,'08_qwen')
# Curvas de Qwen14B: pérdida frente a F1 con umbral fijo 0,5.
h=json.loads((D/'qwen14b_history.json').read_text());epochs=[r['epoch'] for r in h];fig,(ax,bx)=plt.subplots(1,2,figsize=(6.5,2.9))
ax.plot(epochs,[r['train_loss'] for r in h],'-o',label='Entrenamiento',color=C['blue'],markersize=4);ax.plot(epochs,[r['validation_at_0_5']['loss'] for r in h],'-s',label='Validación',color=C['orange'],markersize=4);ax.set(xlabel='Época',ylabel='BCE ponderada');ax.set_xticks(epochs);ax.legend(frameon=False,fontsize=8);clean(ax,'y')
bx.plot(epochs,[r['validation_at_0_5']['f1'] for r in h],'-o',color=C['teal'],markersize=4);bx.scatter([2],[h[1]['validation_at_0_5']['f1']],s=80,facecolors='none',edgecolors=C['dark']);bx.set(xlabel='Época',ylabel='F1 macro de validación a 0,5',ylim=(.30,.42));bx.set_xticks(epochs);clean(bx,'y')
fig.tight_layout(w_pad=2);save(fig,'09_qwen14b_curvas')
# Menciones léxicas: no equivalen a proporciones de categorías oficiales.
lx=csv('lexical_signals.csv').set_index('theme');mapping={'language_llm_nlp':'Lenguaje / LLM / NLP','multimodal':'Multimodal / visión-lenguaje','diffusion':'Difusión','convolutional':'Convoluciones / CNN'}
# Nombre exacto de la señal CNN se resuelve sin modificar sus valores.
if 'convolutional' not in lx.index:
 cnn=[n for n in lx.index if 'conv' in n or 'cnn' in n];assert len(cnn)==1;mapping[cnn[0]]=mapping.pop('convolutional')
ss=lx.loc[list(mapping)];fig,ax=plt.subplots(figsize=(6.4,3.2));yp=np.arange(len(ss));w=.34
ax.barh(yp-w/2,100*ss.train_rate,w,label='Train (un registro por grupo)',color=C['blue']);ax.barh(yp+w/2,100*ss.test_rate,w,label='Test',color=C['orange']);ax.set_yticks(yp,[mapping[n] for n in ss.index]);ax.invert_yaxis();ax.set_xlim(0,27);ax.set_xlabel('Documentos con alguna mención (%)');ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),frameon=False,fontsize=8);clean(ax)
for j,col in enumerate(['train_rate','test_rate']):
 for i,v in enumerate(100*ss[col]):ax.text(v+.35,i+(-w/2 if j==0 else w/2),f'{v:.1f}'.replace('.',','),fontsize=8,va='center')
fig.tight_layout();save(fig,'10_cambio_lexico')
# Diagnóstico por categoría de SciBERT, en anexo.
p=csv('encoder_per_label.csv');p=p[p.model=='SciBERT'].sort_values('support',ascending=True);fig,(ax,bx)=plt.subplots(1,2,sharey=True,figsize=(6.5,4.8),gridspec_kw={'width_ratios':[1,1.2]})
yp=np.arange(len(p));ax.barh(yp,p.support,color=C['gray'],height=.65);ax.set_yticks(yp,p.label,fontsize=8.3);ax.set_xscale('log');ax.set_xlabel('Positivos en validación (log)');ax.grid(axis='x',alpha=.25);bx.barh(yp,p.f1,color=C['teal'],height=.65);bx.set_xlim(0,1.08);bx.set_xlabel('F1 macro por categoría*');bx.set_xlabel('F1 por categoría (media de dos semillas)');clean(bx)
fig.tight_layout();save(fig,'11_por_categoria')

# Tablas LaTeX: datos numéricos siempre procedentes de los CSV.
def esc(s):return str(s).replace('\\','\\textbackslash{}').replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')
def num(v,d=4):return r'\num{'+f'{float(v):.{d}f}'+'}'
def integer(v):return r'\num{'+str(int(v))+'}'
def table(name,caption,label,headers,rows,align=None,note=''):
 align=align or 'l'+'r'*(len(headers)-1)
 text='\\begin{table}[!htbp]\n\\centering\n\\small\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\begin{tabular}{'+align+'}\n\\toprule\n'+' & '.join(headers)+r' \\'+'\n\\midrule\n'
 text+='\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
 if note:text+='\\par\\vspace{4pt}\\begin{minipage}{.97\\linewidth}\\footnotesize '+note+'\\end{minipage}\n'
 text+='\\end{table}\n'
 if name.startswith(('11_','12_')):text=text.replace('[!htbp]','[H]')
 if name.startswith('12_'):text=text.replace('\\small','\\footnotesize\n\\renewcommand{\\arraystretch}{1.0}',1)
 (T/name).write_text(text,encoding='utf8')
splits=csv('split_counts.csv');table('01_particiones.tex','Particiones del protocolo de Transformers y efecto de la deduplicación exacta.','tab:particiones',['Conjunto','Registros','Porcentaje','Grupos','Únicos exactos'],[[{'train':'Entrenamiento','validation':'Validación','holdout':'Holdout'}[r.split],integer(r.original_rows),num(r.percentage,2)+r'\,\%',integer(r.groups),integer(r.exact_unique)] for r in splits.itertuples()],note='La experimentación principal utiliza entrenamiento deduplicado y todas las filas originales de validación y holdout. Los grupos se construyen con coincidencias de título o resumen normalizados; no equivalen a la deduplicación exacta.')
table('02_encoders.tex','Comparación de encoders con la política común de umbrales.','tab:encoders',['Modelo','LR','F1 validación','DE','F1 cruzado'],[[esc(r.model),r'$'+f'{r.lr:.0e}'.replace('e-0',r'\cdot10^{-')+'}$',num(r.f1),num(r.std),num(r.crossfit)] for r in e.itertuples()],note='Media de las semillas 42 y 123. DE: desviación estándar muestral. F1 cruzado: ajuste de umbrales en tres bloques de validación separados por grupos. Esta medida no incluye una selección independiente del modelo.')
# Reescribir LR de forma inequívoca y sin notación de exponentes ambigua.
f=T/'02_encoders.tex';st=f.read_text();import re;st=re.sub(r'\$([235])\\cdot10\^\{-(5)\}\$',lambda m:'$'+m.group(1)+r'\times10^{-'+m.group(2)+'}$',st);f.write_text(st)
lo=csv('losses.csv');ren={('weighted_bce','f1'):'BCE ponderada; selección F1',('weighted_bce','average_precision_macro'):'BCE ponderada; selección AP',('asl','f1'):'ASL',('distribution_balanced','f1'):'Distribution-balanced'}
table('03_perdidas.tex','Funciones de pérdida y criterio de selección en SciBERT.','tab:perdidas',['Configuración','F1 validación','DE','F1 cruzado'],[[ren[(r.loss,r.selection_metric)],num(r.validation_f1),num(r.validation_std),num(r.crossfit_f1)] for r in lo.itertuples()],note='Mismas semillas 42 y 123, entrada y presupuesto de entrenamiento. La escala de pérdida no es comparable entre objetivos diferentes.')
table('04_umbrales.tex','Efecto de la decisión por umbrales en el ensemble Qwen seleccionado.','tab:umbrales',['Regla de decisión','F1 macro','Accuracy','Hamming loss'],[['Umbral fijo 0,5',num(qm['at_0_5']['f1']),num(qm['at_0_5']['accuracy']),num(qm['at_0_5']['hamming_loss'])],['Umbrales ajustados',num(qm['validation']['f1']),num(qm['validation']['accuracy']),num(qm['validation']['hamming_loss'])],['Ajuste cruzado de umbrales',num(qm['crossfit']['f1']),num(qm['crossfit']['accuracy']),num(qm['crossfit']['hamming_loss'])]],note='Las tres filas utilizan las mismas probabilidades de validación. La segunda ajusta y evalúa umbrales sobre los mismos datos; la tercera separa únicamente ese ajuste mediante grupos.')
ref=csv('qwen_initial.csv');qs=[]
for lr in [5e-5,1e-4]:
 z=ref[(ref.family=='Qwen3-4B LoRA') & np.isclose(ref.lr,lr,atol=0,rtol=1e-8)];qs.append([r'$5\times10^{-5}$' if lr==5e-5 else r'$10^{-4}$',num(z.validation_f1.mean()),num(z.validation_f1.std()),num(z.crossfit_f1.mean())])
table('05_qwen_lr.tex','Primera comparación de learning rates en Qwen 4B con LoRA.','tab:qwenlr',['LR de LoRA','F1 validación','DE','F1 cruzado'],qs,note='Cabeza con LR $10^{-3}$, cuatro épocas y semillas 42 y 123. El resto de la receta se mantiene fijo.')
qrows=[[r'4B individual; cabeza $10^{-3}$','42',num(q4.validation_f1),num(q4.crossfit_f1)],[r'8B individual; cabeza $3\times10^{-4}$','123',num(q8.validation_f1),num(q8.crossfit_f1)],['Ensemble 4B + 8B','42 y 123',num(qm['validation']['f1']),num(qm['crossfit']['f1'])]]
table('06_qwen_modelos.tex','Mejores individuos de Qwen y ensemble seleccionado.','tab:qwenmodelos',['Configuración','Semilla','F1 validación','F1 cruzado'],qrows,note='Los dos individuos son los mejores de cada tamaño entre los ensayos incluidos. No son los miembros exactos del ensemble: este combina 4B con cabeza LR $3\times10^{-4}$ y 8B con cabeza LR $10^{-3}$, con dos semillas por tamaño.')
q14=csv('qwen14b.csv');rnames={'reference_qwen4b8b':'Ensemble 4B + 8B','qwen14b25_reference75':r'25\,\% 14B + 75\,\% ensemble','qwen14b50_reference50':r'50\,\% 14B + 50\,\% ensemble','qwen14b_single':'Qwen 14B individual'}
table('07_qwen14b.tex','Qwen 14B y su complementariedad con el ensemble de referencia.','tab:qwen14b',['Sistema','F1 validación','F1 cruzado'],[[rnames[r['name']],num(r.validation_f1),num(r.crossfit_f1)] for _,r in q14.iterrows()],note='14B se evalúa con una sola semilla. Su checkpoint tiene postentrenamiento; las referencias 4B y 8B son Base. La comparación no aísla exclusivamente el efecto del tamaño.')
sr=csv('scibert_refit.csv');qr=csv('qwen_refit.csv');qr=qr[qr.ensemble=='secondary_head3em4_4b_8b'];rows=[]
for r in sr.itertuples():rows.append(['SciBERT','Train' if r.training_scope=='train_only' else 'Train + validación',num(r.f1),num(r.accuracy),num(r.hamming_loss)])
for r in qr.itertuples():rows.append(['Ensemble Qwen','Train' if r.training=='original' else 'Train + validación',num(r.f1),num(r.accuracy),num(r.hamming_loss)])
table('08_holdout.tex','Evaluación descriptiva en holdout antes y después de reentrenar.','tab:holdout',['Sistema','Entrenamiento','F1 macro','Accuracy','Hamming loss'],rows,note='Se mantienen los umbrales fijados antes de evaluar holdout. El conjunto unido de train y validación contiene 27.683 registros exactos únicos. La comparación es descriptiva y no equivale a una mejora garantizada por añadir datos.')
kn=csv('scibert_knn.csv');kr=kn[kn.name.isin(['ensemble4_control','ensemble4_k3_softmax'])];table('09_knn.tex','Complemento kNN del ensemble SciBERT de cuatro semillas.','tab:knn',['Sistema','F1 validación','F1 cruzado'],[['SciBERT, cuatro semillas' if r['name']=='ensemble4_control' else 'SciBERT + kNN (k=3)',num(r.validation_f1),num(r.crossfit_f1)] for _,r in kr.iterrows()],note='Semillas 7, 42, 123 y 2026. El sistema enviado utiliza mezcla kNN de peso 0,4 y voto softmax con temperatura 0,1; los vecinos se agregan por grupo de entrenamiento.')
o=csv('official_results.csv');table('10_test.tex','Resultados oficiales de las entregas comunicados por los autores.','tab:test',['Sistema enviado','F1 macro en test'],[[esc(r.system),num(r.f1,3)] for r in o.itertuples()],align='lr',note='Las puntuaciones se transcriben de la evaluación oficial comunicada por los autores. El 0,244 corresponde al reentrenamiento con todos los datos y umbrales ajustados heredados; el 0,172 corresponde a SciBERT con kNN. Las etiquetas del test no están disponibles para el equipo.')
# Tabla de 28 categorías en anexo, con umbrales congelados del ensemble de referencia.
qt=csv('qwen_thresholds.csv').set_index('label');s=csv('label_support.csv');rows=[[r.label,integer(r.train_effective),integer(r.validation_original),integer(r.holdout_original),num(qt.loc[r.label,'threshold'])] for r in s.itertuples()]
table('11_categorias.tex','Soporte por categoría y umbrales del ensemble Qwen original.','tab:categorias',['Categoría','Train efectivo','Validación','Holdout',r'$t_c$'],rows,note='Los soportes de validación y holdout cuentan las filas originales. Los umbrales se ajustaron con validación y se heredaron en la exportación calibrada del reentrenamiento final; también se generó una exportación alternativa con umbral 0,5.')
# Inventario completo de ablaciones controladas, para el anexo.
aa=csv('scibert_ablations.csv');nm={**names,'reference':'Referencia: CLS','mean_lr3em5':'Media; LR 3e-5','mean_lr1em5':'Media; LR 1e-5','llrd090':'LR por capas (0,90)','mean_last4':'Media de las últimas 4 capas'}
table('12_ablaciones_completas.tex','Ablaciones controladas de SciBERT con semillas 42 y 123.','tab:ablationall',['Configuración','F1 validación','DE','F1 cruzado'],[[nm[r.variant],num(r.f1),num(r.std),num(r.crossfit_f1)] for r in aa.itertuples()])
print('Generadas',len(list(F.glob('*.pdf'))),'figuras vectoriales y',len(list(T.glob('*.tex'))),'tablas LaTeX.')
