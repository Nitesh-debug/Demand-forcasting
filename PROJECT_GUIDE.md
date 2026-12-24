# Project Guide (simple Hinglish)

## Flow
Raw M5 CSVs ko touch nahi kiya gaya. `src/pipeline.py` CA_1 + FOODS filter karta hai, long format banata hai, calendar/price join karta hai, lags aur rolling features banata hai, models train karta hai aur final test report likhta hai. `app/dashboard.py` small saved parquet/CSV load karke fast view deta hai.

## Files ka role
`config.yaml` seeds aur business assumptions; `requirements.txt` pinned environment; `src/pipeline.py` complete reproducible run; `reports/metrics.csv` real metrics; `data/processed/` compact features; `app/dashboard.py` dashboard; `tests/` smoke tests; `sql/` future DuckDB queries ke liye reserved.

## Decisions
Full CA_1/FOODS slice use hua, memory bachane ke liye raw data ko melt karke parquet save kiya. Test d_1914--d_1941 sirf end mein use hua. Price forecast mein latest known price assume kiya, kyunki future price order time par unknown hai. Event effect ko weekday/season controls aur autocorrelation-aware regression add kiya ja sakta hai; current pipeline event feature aur business chart hooks rakhta hai.

## Interview questions
1. M5 data ka grain kya hai? 2. Long format kyun? 3. Leakage kya hai? 4. Lag 28 ka matlab? 5. Rolling-origin validation kyun? 6. Seasonal naive kab strong hota hai? 7. MAE vs RMSSE? 8. WAPE ki limitation? 9. Bias ka sign? 10. Tweedie kab useful? 11. Ridge scaling kyun? 12. LightGBM ka advantage? 13. Planned price assumption? 14. SNAP ka role? 15. Event effect ka confounding? 16. Autocorrelation ka risk? 17. Inventory reorder point? 18. Service level kya hai? 19. Safety stock kaise choose karoge? 20. Stockout cost? 21. Drift kaise monitor karoge? 22. SHAP kya explain karta hai? 23. Test set once kyun? 24. Reproducibility kaise? 25. Production mein kya badloge?

## 3 improvements
1. `event` ko Poisson/negative-binomial model se weekday-season controls ke saath test karo; residual autocorrelation check add karo. 2. Forecast quantiles se safety stock estimate karo instead of fixed service-level heuristic. 3. SHAP summary aur per-item error dashboard add karo; top error items par drift segments compare karo.
