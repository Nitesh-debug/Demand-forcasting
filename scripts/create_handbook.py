from pathlib import Path
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf'; OUT.mkdir(parents=True,exist_ok=True)
metrics=pd.read_csv(ROOT/'reports/metrics.csv')
styles=getSampleStyleSheet()
styles['Title'].fontSize=24
styles['Heading2'].fontSize=17
styles.add(ParagraphStyle(name='TitleCenter',parent=styles['Title'],alignment=TA_CENTER,textColor=colors.HexColor('#123B5D'),spaceAfter=24))
styles.add(ParagraphStyle(name='H',parent=styles['Heading2'],textColor=colors.HexColor('#123B5D'),spaceBefore=18,spaceAfter=8))
styles.add(ParagraphStyle(name='Body2',parent=styles['BodyText'],fontSize=11,leading=17,spaceAfter=10))
def footer(canvas,doc):
    canvas.saveState(); canvas.setFont('Helvetica',8); canvas.setFillColor(colors.grey)
    canvas.drawString(40,25,'Retail Demand Forecasting | Hinglish Interview Handbook')
    canvas.drawRightString(555,25,f'Page {doc.page}'); canvas.restoreState()
story=[Paragraph('Retail Demand Forecasting & Inventory Planning',styles['TitleCenter']),Paragraph('Hinglish Interview Handbook',styles['Heading2']),Spacer(1,12),Paragraph('Business question: CA_1 Walmart store mein FOODS category ke har item ki next 28 days demand kitni hogi, aur reorder kab/kitna karna chahiye?',styles['Body2']),Paragraph('Project flow',styles['H']),Paragraph('Raw M5 CSVs read-only rakhe gaye. Pipeline data ko long format mein convert karti hai, calendar aur price join karti hai, leakage-safe lag/rolling features banati hai, models compare karti hai, metrics save karti hai aur Streamlit dashboard ko compact outputs deti hai.',styles['Body2']),Paragraph('Actual final test results (d_1914 to d_1941)',styles['H'])]
data=[['Model','MAE','RMSSE','WAPE','Bias']]+[[r.model,f'{r.MAE:.3f}',f'{r.RMSSE:.3f}',f'{r.WAPE:.3f}',f'{r.bias:.3f}'] for r in metrics.itertuples()]
t=Table(data,colWidths=[150,75,75,75,75]); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#123B5D')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.4,colors.grey),('ALIGN',(1,1),(-1,-1),'RIGHT'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.whitesmoke,colors.HexColor('#EAF2F8')])]))
story += [t,Paragraph('25 interview questions - short answers',styles['H'])]
qs=['1. M5 data ka grain? Item-store-day sales; calendar, price aur SNAP supplementary tables hain.','2. Long format kyun? Groupby, lag, rolling aur model training simple aur scalable hoti hai.','3. Leakage kya hai? Future sales ya future-only information feature mein aa jana.','4. Test set once kyun? Honest final generalization estimate ke liye.','5. Rolling-origin validation kyun? Time order preserve karke realistic cutoffs test karne ke liye.','6. Seasonal naive kab useful? Strong weekly seasonality aur sparse data mein.','7. MAE vs RMSSE? MAE units mein; RMSSE scale-normalized comparison hai.','8. WAPE limitation? Low-volume items mein unstable ho sakta hai.','9. Bias ka sign? Positive over-forecast, negative under-forecast.','10. Planned price assumption? Latest known price horizon ke liye hold kiya.','11. SNAP ka role? Calendar demand signal.','12. Event effect ka risk? Event weekday/season ke saath confounded ho sakta hai.','13. Ridge kyun? Correlated lags ke saath stable regularization.','14. LightGBM advantage? Nonlinear interactions capture karta hai.','15. Tweedie kab? Non-negative, zero-heavy demand ke liye.','16. Reorder point? Lead-time demand plus safety stock.','17. Service level? Protection period cover hone ki desired probability.','18. Safety stock? Error quantile, lead time aur service level se.','19. Stockout cost? Lost sales aur customer impact.','20. SHAP kya? Prediction mein feature contributions.','21. Drift kaise? Error, volume, price aur feature distributions monitor karo.','22. Autocorrelation kyun? Residual dependence se uncertainty underestimate ho sakti hai.','23. Reproducibility? Pinned requirements, seed, config, one-command run.','24. Production concern? Freshness, retraining, monitoring, fallback.','25. Next improvement? Quantile forecasts, promotions, supplier constraints, per-item policy.']
for q in qs: story.append(Paragraph(q,styles['Body2']))
story += [PageBreak(),Paragraph('Limitations and honest status',styles['H']),Paragraph('Rolling validation, inventory simulation, LightGBM MAE/Tweedie, MLflow logging, smoke tests and CI workflow are implemented. SHAP is still unavailable in the current environment. Matplotlib is installed but its local package is broken, so final EDA image generation needs a clean reinstall. Event testing shows significant association but high residual autocorrelation, so it should not be read as causal. Interview mein these limitations clearly explain karein.',styles['Body2']),Paragraph('How to run',styles['H']),Paragraph('python -m pip install -r requirements.txt<br/>python -m src.pipeline<br/>python -m pytest<br/>streamlit run app/dashboard.py',styles['Body2'])]
SimpleDocTemplate(str(OUT/'project_handbook_hinglish.pdf'),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=40,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT/'project_handbook_hinglish.pdf')
