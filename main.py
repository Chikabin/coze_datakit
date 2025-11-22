import os, json, base64, pandas as pd, numpy as np
from io import BytesIO
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
import matplotlib, seaborn as sns
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import uvicorn

app = FastAPI(title="CozeDataKit", version="1.0")
UPLOAD_DIR = "tmp"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def upload_png(fig, filename: str) -> str:
    path = os.path.join(UPLOAD_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    # 本地调试把 tmp 当静态目录，返回可访问链接
    return f"http://localhost:9000/static/{filename}"

# ----------- /describe -----------
@app.post("/describe")
def describe(csv_url: str = Query(...), columns: str = Query("")):
    try:
        df = pd.read_csv(csv_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"read csv error: {e}")
    target = columns.split(",") if columns else df.columns
    miss = df[target].isnull().mean().to_dict()
    desc = df[target].describe().to_dict()
    return {"shape": df.shape, "dtypes": df[target].dtypes.astype(str).to_dict(),
            "missing_ratio": miss, "describe": desc}

# ----------- /clean -----------
@app.post("/clean")
def clean(csv_url: str = Query(...),
          na_strategy: str = Query("drop", regex="^(drop|mean|median|ffill|bfill|0)$"),
          dtype: str = Query("{}"), drop_duplicates: bool = Query(True)):
    try:
        df = pd.read_csv(csv_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"read csv error: {e}")
    before = len(df)
    if na_strategy == "drop":
        df = df.dropna()
    elif na_strategy in ("mean", "median"):
        df = df.fillna(df.select_dtypes(include=np.number).agg(na_strategy))
    elif na_strategy == "ffill":
        df = df.fillna(method="ffill")
    elif na_strategy == "bfill":
        df = df.fillna(method="bfill")
    elif na_strategy == "0":
        df = df.fillna(0)
    if dtype != "{}":
        df = df.astype(json.loads(dtype))
    if drop_duplicates:
        df = df.drop_duplicates()
    out_name = "cleaned.csv"
    out_path = os.path.join(UPLOAD_DIR, out_name)
    df.to_csv(out_path, index=False)
    return {"cleaned_url": f"http://localhost:9000/static/{out_name}",
            "rows_before": before, "rows_after": len(df)}

# ----------- /corr -----------
@app.post("/corr")
def corr(csv_url: str = Query(...), x: str = Query(...), y: str = Query(...),
         method: str = Query("pearson", regex="^(pearson|spearman)$")):
    try:
        df = pd.read_csv(csv_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"read csv error: {e}")
    if x not in df.columns or y not in df.columns:
        raise HTTPException(status_code=400, detail="x or y not found")
    df2 = df[[x, y]].dropna()
    corr_val = df2[x].corr(df2[y], method=method)
    X = df2[x].values.reshape(-1, 1)
    yv = df2[y].values
    reg = LinearRegression().fit(X, yv)
    y_pred = reg.predict(X)
    r2 = r2_score(yv, y_pred)
    plt.figure(figsize=(5, 3))
    sns.regplot(x=x, y=y, data=df2, line_kws={"color": "red"})
    plt.title(f"{x} vs {y} (r={corr_val:.2f})")
    png_url = upload_png(plt, "corr.png")
    return {"corr": round(corr_val, 4),
            "linear_reg": {"slope": round(reg.coef_[0], 4),
                           "intercept": round(reg.intercept_, 4),
                           "r2": round(r2, 4)},
            "scatter_plot": png_url}

# ----------- /forecast -----------
@app.post("/forecast")
def forecast(csv_url: str = Query(...), date_col: str = Query(...),
             target_col: str = Query(...), periods: int = Query(30, ge=1, le=365),
             freq: str = Query("D", regex="^(D|W|M)$")):
    try:
        df = pd.read_csv(csv_url, parse_dates=[date_col])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"read csv error: {e}")
    df = df[[date_col, target_col]].dropna().rename(columns={date_col: "ds", target_col: "y"})
    model = Prophet(daily_seasonality=(freq == "D"))
    model.fit(df)
    future = model.make_future_dataframe(periods=periods, freq=freq)
    fc = model.predict(future)
    # 简单误差
    cut = int(len(df) * 0.8)
    mape, rmse = None, None
    if cut > 10:
        train = df.iloc[:cut]
        test = df.iloc[cut:]
        m = Prophet().fit(train)
        test_future = m.make_future_dataframe(periods=len(test), freq=freq)
        test_pred = m.predict(test_future).tail(len(test))
        mape = np.mean(np.abs((test["y"] - test_pred["yhat"]) / test["y"])) * 100
        rmse = np.sqrt(np.mean((test["y"] - test_pred["yhat"]) ** 2))
    fc_file = "forecast.csv"
    fc_path = os.path.join(UPLOAD_DIR, fc_file)
    fc.to_csv(fc_path, index=False)
    fig = model.plot(fc)
    png_url = upload_png(fig, "forecast.png")
    return {"forecast_csv": f"http://localhost:9000/static/{fc_file}",
            "forecast_plot": png_url,
            "metrics": {"mape": round(mape, 2) if mape else None,
                        "rmse": round(rmse, 2) if rmse else None}}

# ----------- 静态文件托管 -----------
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory=UPLOAD_DIR), name="static")

# ----------- 本地入口 -----------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9000)