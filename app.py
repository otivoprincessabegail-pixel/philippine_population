import io
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

st.set_page_config(page_title="Philippine Population Dashboard", page_icon="🇵🇭", layout="wide")

st.markdown("""
<style>
  .main {background: #f5f8fc;}
  [data-testid="stMetric"] {background: white; padding: 16px; border: 1px solid #e5edf5; border-radius: 12px;}
  .hero {background: linear-gradient(110deg,#073b70,#087eaa); padding: 26px 30px; border-radius: 16px; color: white; margin-bottom: 18px;}
  .hero h1 {color:white; margin:0; font-size:2rem;}
  .hero p {color:#e5f4ff; margin:7px 0 0 0;}
  .note {background:#fff8e6; border-left:4px solid #e5a000; padding:12px 15px; border-radius:8px;}
  h2, h3 {color:#123a61;}
</style>
<div class="hero">
  <h1>🇵🇭 Philippine Population Dashboard</h1>
  <p>Population Data Analytics • Regional Insights • Machine Learning Predictions</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("Dashboard Menu")
st.sidebar.caption("Upload the population dataset to begin.")
upload = st.sidebar.file_uploader("Upload Excel or CSV dataset", type=["xlsx", "xls", "csv"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Required columns**")
st.sidebar.code("Year | Region | Population")
st.sidebar.caption("For Excel files, the app first looks for the sheet named 'Annual Long Format'.")

@st.cache_data(show_spinner=False)
def load_data(file_bytes, filename):
    if filename.lower().endswith('.csv'):
        raw = pd.read_csv(io.BytesIO(file_bytes))
    else:
        try:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Annual Long Format")
        except Exception:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    raw.columns = raw.columns.astype(str).str.strip()
    needed = {"Year", "Region", "Population"}
    missing = needed - set(raw.columns)
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(sorted(missing)))
    raw["Year"] = pd.to_numeric(raw["Year"], errors="coerce")
    raw["Population"] = pd.to_numeric(raw["Population"], errors="coerce")
    raw["Region"] = raw["Region"].astype("string").str.strip()
    cleaned = raw.dropna(subset=["Year", "Region", "Population"]).copy()
    cleaned = cleaned[(cleaned["Population"] > 0) & (cleaned["Region"] != "")]
    cleaned["Year"] = cleaned["Year"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["Year", "Region"])
    cleaned = cleaned.sort_values(["Region", "Year"]).reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No valid population records were found.")
    return raw, cleaned


def make_quarterly(df):
    rows = []
    for region, group in df.groupby("Region"):
        series = group.sort_values("Year").set_index("Year")["Population"]
        years = range(int(series.index.min()), int(series.index.max()) + 1)
        series = series.reindex(years).interpolate(method="linear", limit_direction="both")
        for year, population in series.items():
            rows.append({"Year": year, "Quarter": 1, "Region": region,
                         "Population": float(population), "Data Type": "Annual value (Q1 marker)"})
            nxt = series.get(year + 1, np.nan)
            for quarter in (2, 3, 4):
                if pd.notna(nxt):
                    estimate = population + ((quarter - 1) / 4) * (nxt - population)
                    rows.append({"Year": year, "Quarter": quarter, "Region": region,
                                 "Population": float(estimate), "Data Type": "Synthetic quarterly estimate"})
    q = pd.DataFrame(rows)
    q["Time"] = q["Year"] + (q["Quarter"] - 1) / 4
    return q


def format_pop(value):
    return f"{value:,.0f}"

if upload is None:
    st.info("Upload your Philippine population Excel or CSV file using the sidebar to view the dashboard.")
    st.subheader("What this system includes")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 📊 Descriptive Analytics\nPopulation trends, regional rankings, population share, and summary statistics.")
    c2.markdown("### 🤖 Machine Learning\nLinear Regression, Random Forest Regressor, Logistic Regression, and Random Forest Classifier.")
    c3.markdown("### 📈 Model Evaluation\nRegression metrics, classification metrics, ROC curves, confusion matrices, and model comparison.")
    st.markdown("<div class='note'>The app does not invent official population figures. Upload the dataset used in your analysis. Quarterly records generated by interpolation are estimates, not official observations.</div>", unsafe_allow_html=True)
    st.stop()

try:
    raw, df = load_data(upload.getvalue(), upload.name)
except Exception as e:
    st.error(f"Unable to read the dataset: {e}")
    st.stop()

quarterly = make_quarterly(df)
latest_year = int(df["Year"].max())
first_year = int(df["Year"].min())
latest = df[df["Year"] == latest_year].sort_values("Population", ascending=False)
national = df[df["Region"].str.contains("Philippines|National Total", case=False, regex=True, na=False)]
if not national.empty:
    trend = national.groupby("Year", as_index=False)["Population"].sum()
    trend_title = "Philippine population trend"
else:
    trend = df.groupby("Year", as_index=False)["Population"].sum()
    trend_title = "Sum of regional population estimates"

st.success(f"Dataset loaded successfully: {len(df):,} cleaned annual records across {df['Region'].nunique()} regions.")

# Filters
st.sidebar.subheader("Filters")
year_range = st.sidebar.slider("Year range", first_year, latest_year, (first_year, latest_year))
regions = sorted(df["Region"].dropna().unique().tolist())
selected_regions = st.sidebar.multiselect("Select regions", regions, default=regions)
filtered = df[(df["Year"].between(year_range[0], year_range[1])) & (df["Region"].isin(selected_regions))]
if filtered.empty:
    st.warning("No records match the selected filters. Please change your filters.")
    st.stop()

# KPI cards
latest_filtered = filtered[filtered["Year"] == filtered["Year"].max()]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest year in view", str(int(filtered["Year"].max())))
k2.metric("Regions selected", f"{filtered['Region'].nunique():,}")
k3.metric("Population records", f"{len(filtered):,}")
k4.metric("Population total (latest year)", format_pop(latest_filtered["Population"].sum()))

# Tabs
tab_overview, tab_regions, tab_data, tab_ml = st.tabs(["Overview", "Regional Analysis", "Data Explorer", "Machine Learning"])

with tab_overview:
    st.subheader("Population Overview")
    st.caption("The total shown is the sum of the selected regional records unless a national total is explicitly supplied in the dataset.")
    trend_f = trend[trend["Year"].between(year_range[0], year_range[1])]
    fig = px.line(trend_f, x="Year", y="Population", markers=True, title=trend_title,
                  labels={"Population": "Population", "Year": "Year"})
    fig.update_layout(height=390, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        rank = latest[latest["Region"].isin(selected_regions)].head(10).sort_values("Population")
        fig2 = px.bar(rank, x="Population", y="Region", orientation="h", title=f"Top regions by population ({latest_year})", text_auto=".3s")
        fig2.update_layout(height=420)
        st.plotly_chart(fig2, use_container_width=True)
    with right:
        share = latest[latest["Region"].isin(selected_regions)].head(10)
        fig3 = px.pie(share, names="Region", values="Population", hole=.35, title=f"Population share of top 10 regions ({latest_year})")
        fig3.update_layout(height=420)
        st.plotly_chart(fig3, use_container_width=True)
    st.subheader("Population Summary")
    st.dataframe(filtered["Population"].describe().rename("Population").to_frame().style.format("{:.2f}"), use_container_width=True)

with tab_regions:
    st.subheader("Compare Regions")
    if not selected_regions:
        st.info("Select at least one region in the sidebar.")
    else:
        regional = filtered.groupby(["Year", "Region"], as_index=False)["Population"].sum()
        fig4 = px.line(regional, x="Year", y="Population", color="Region", markers=True, title="Regional population trends")
        fig4.update_layout(height=500)
        st.plotly_chart(fig4, use_container_width=True)
        latest_compare = df[(df["Year"] == df["Year"].max()) & df["Region"].isin(selected_regions)].sort_values("Population", ascending=False)
        st.dataframe(latest_compare, use_container_width=True, hide_index=True)

with tab_data:
    st.subheader("Cleaned Annual Dataset")
    st.write("The app removes rows with missing required values, non-positive population, and duplicate Year–Region combinations.")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data (CSV)", csv, "filtered_population_data.csv", "text/csv")
    st.subheader("Quarterly Interpolation")
    st.markdown("<div class='note'>Quarterly values are mathematically interpolated estimates between annual observations. They are synthetic estimates and must not be presented as official quarterly population counts.</div>", unsafe_allow_html=True)
    qview = quarterly[quarterly["Region"].isin(selected_regions) & quarterly["Year"].between(year_range[0], year_range[1])]
    st.metric("Quarterly estimate records", f"{len(qview):,}")
    st.dataframe(qview.head(500), use_container_width=True, hide_index=True)
    st.download_button("Download quarterly estimates (CSV)", qview.to_csv(index=False).encode("utf-8"), "quarterly_population_estimates.csv", "text/csv")

with tab_ml:
    st.subheader("Machine Learning Model Evaluation")
    st.write("The models use Year, Quarter, and Region to estimate population or classify whether a record is above its region's median population.")
    st.markdown("<div class='note'>The notebook's chronological split uses records through 2022 for training and records after 2022 for testing. Classification labels are based on each region's median in the supplied annual dataset.</div>", unsafe_allow_html=True)
    if st.button("Run four prediction models", type="primary"):
        with st.spinner("Training and evaluating the four models..."):
            model_df = quarterly.copy()
            medians = df.groupby("Region")["Population"].median()
            model_df["Above_Region_Median"] = (model_df["Population"] > model_df["Region"].map(medians)).astype(int)
            cutoff = 2022
            train = model_df[model_df["Year"] <= cutoff].copy()
            test = model_df[model_df["Year"] > cutoff].copy()
            if train.empty or test.empty:
                st.error("The dataset needs records on or before 2022 and after 2022 to use the notebook's chronological split.")
            elif train["Above_Region_Median"].nunique() < 2:
                st.error("The training data contains only one classification class. The classification models cannot be trained reliably.")
            else:
                Xtr, Xte = train[["Year", "Quarter", "Region"]], test[["Year", "Quarter", "Region"]]
                ytr, yte = train["Population"], test["Population"]
                ytrc, ytec = train["Above_Region_Median"], test["Above_Region_Median"]
                def preprocessor():
                    return ColumnTransformer([
                        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["Year", "Quarter"]),
                        ("region", OneHotEncoder(handle_unknown="ignore"), ["Region"])
                    ])
                reg_models = {"Linear Regression": LinearRegression(), "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)}
                cls_models = {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"), "Random Forest Classifier": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", min_samples_leaf=2)}
                reg_rows, cls_rows, trained = [], [], {}
                for name, algo in reg_models.items():
                    pipe = Pipeline([("preprocessor", preprocessor()), ("model", algo)])
                    pipe.fit(Xtr, ytr)
                    pred = pipe.predict(Xte)
                    reg_rows.append({"Model": name, "Task": "Regression", "MAE": mean_absolute_error(yte, pred), "RMSE": np.sqrt(mean_squared_error(yte, pred)), "R²": r2_score(yte, pred)})
                for name, algo in cls_models.items():
                    pipe = Pipeline([("preprocessor", preprocessor()), ("model", algo)])
                    pipe.fit(Xtr, ytrc)
                    pred = pipe.predict(Xte)
                    prob = pipe.predict_proba(Xte)[:, 1]
                    auc = roc_auc_score(ytec, prob) if ytec.nunique() == 2 else np.nan
                    cls_rows.append({"Model": name, "Task": "Classification", "Accuracy": accuracy_score(ytec, pred), "Precision": precision_score(ytec, pred, zero_division=0), "Recall": recall_score(ytec, pred, zero_division=0), "F1 Score": f1_score(ytec, pred, zero_division=0), "ROC AUC": auc})
                    trained[name] = (pipe, pred, prob)
                st.markdown("#### Regression results")
                st.dataframe(pd.DataFrame(reg_rows).style.format({"MAE":"{:,.2f}","RMSE":"{:,.2f}","R²":"{:.4f}"}), use_container_width=True, hide_index=True)
                st.markdown("#### Classification results")
                st.dataframe(pd.DataFrame(cls_rows).style.format({"Accuracy":"{:.2%}","Precision":"{:.3f}","Recall":"{:.3f}","F1 Score":"{:.3f}","ROC AUC":"{:.3f}"}), use_container_width=True, hide_index=True)
                col_a, col_b = st.columns(2)
                for (name, (pipe, pred, prob)), col in zip(trained.items(), [col_a, col_b]):
                    with col:
                        cm = confusion_matrix(ytec, pred, labels=[0,1])
                        figcm = px.imshow(cm, text_auto=True, x=["Below median", "Above median"], y=["Below median", "Above median"], color_continuous_scale="Blues", title=f"Confusion Matrix: {name}")
                        figcm.update_layout(height=360)
                        st.plotly_chart(figcm, use_container_width=True)
                if ytec.nunique() == 2:
                    figroc = go.Figure()
                    for name, (_, _, prob) in trained.items():
                        fpr, tpr, _ = roc_curve(ytec, prob)
                        auc = roc_auc_score(ytec, prob)
                        figroc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc:.3f})"))
                    figroc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash"), name="Random classifier"))
                    figroc.update_layout(title="ROC Curve Comparison", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=430)
                    st.plotly_chart(figroc, use_container_width=True)
                else:
                    st.warning("ROC curves are unavailable because the test set contains only one class.")
                all_results = pd.concat([pd.DataFrame(reg_rows), pd.DataFrame(cls_rows)], ignore_index=True, sort=False)
                st.markdown("#### Combined model comparison")
                st.dataframe(all_results, use_container_width=True, hide_index=True)
                st.download_button("Download model comparison (CSV)", all_results.to_csv(index=False).encode("utf-8"), "model_comparison_results.csv", "text/csv")
    else:
        st.info("Click **Run four prediction models** to train the models and display their evaluation results.")

st.markdown("---")
st.caption("Philippine Population Dashboard | Local web application | Population data should be checked against its original source before official use.")
