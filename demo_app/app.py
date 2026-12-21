"""MoveEasy client demonstration. Run with streamlit run demo_app/app.py."""
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="MoveEasy | Dispatch preview", page_icon="🚚", layout="wide")
st.markdown("""<style>
.block-container {max-width:1200px;padding-top:3.5rem}
h1,h2,h3 {color:#12394a!important;letter-spacing:-.03em}
[data-testid="stMetric"] {background:#e7f5f2;color:#12394a;padding:14px 20px;border-radius:14px}
</style>""", unsafe_allow_html=True)
st.badge("MOVE EASY   /   DISPATCH DEMO", color="green")
st.title("Which parcels need a closer look?")
path = Path(__file__).resolve().parents[1] / "data" / "demo_predictions.csv"
if not path.exists():
    st.error("Demo predictions are missing. Run python demo_app/build_demo.py first.")
    st.stop()
df = pd.read_csv(path)
st.caption(f"{len(df)} synthetic deliveries · Saved model predictions · No real customer records or actual outcomes")
stage = st.radio("When are you reviewing deliveries?", ["Before assignment", "After assignment"],
                 horizontal=True, index=1)
after = stage == "After assignment"
st.write("Review proposed routes before parcels leave the depot." if after else
         "Check incoming bookings before selecting drivers or planning routes.")
models = ["XGBoost", "Logistic Regression", "Random Forest"]
keys = {m: f"{stage} {m}" for m in models}
for col, (name, key) in zip(st.columns(3), keys.items()):
    col.metric(name, f"{df[key].sum()} to review", help="Count across the full demo batch.")
fraction = df["Review fraction"].iloc[0] if "Review fraction" in df else 0.40
st.caption(f"Review means elevated risk of lateness. Each model uses a cutoff set to flag the riskiest {fraction:.0%} of historical validation bookings. The number flagged here can vary.")
queue, detail = st.tabs(["Dispatch list", "Compare one parcel"])
with queue:
    a, b, c = st.columns(3)
    model = a.selectbox("Show recommendations from", models)
    branch = b.selectbox("Depot", ["All depots", *sorted(df.branch.str.title().unique())])
    mode = c.selectbox("Show", ["Review only", "All parcels", "Models disagree"])
    key = keys[model]
    data = df.copy()
    if branch != "All depots":
        data = data[data.branch.str.title() == branch]
    if mode == "Review only":
        data = data[data[key]]
    if mode == "Models disagree":
        data = data[data[list(keys.values())].nunique(axis=1) > 1]
    order = "Late risk"
    if after:
        order = st.radio("Show highest first", ["Late risk", "Delay if late", "Severe delay risk"], horizontal=True)
        st.caption(f"Delay if late estimates minutes beyond the promised time only if a parcel is late. Severe delay risk ranks the chance of missing the deadline by about {df['Severe threshold'].iloc[0]} minutes or more.")
    sort = {"Late risk":key+" rank", "Delay if late":"Minutes", "Severe delay risk":"Severity rank"}[order]
    data = data.sort_values(sort, ascending=sort!="Minutes")
    table = pd.DataFrame({"Parcel":data.Parcel, "Depot":data.branch.str.title(),
                          "Parcel type":data.parcel_category.str.title(), "Service":data.delivery_priority,
                          "Distance (km)":data.distance_km, "Decision":data[key].map({True:"Review",False:"Routine"})})
    if after:
        table["Stops"] = data.num_stops_on_route.astype(int)
        table["Delay if late"] = data.Minutes.astype(str)+" min"
    st.write(f"**{len(table)} parcels** · {model}")
    st.dataframe(table, hide_index=True, width="stretch", height=360)
    st.download_button("Download this list", table.to_csv(index=False), "dispatch_preview.csv", "text/csv")
with detail:
    chosen = st.selectbox("Parcel reference", df.Parcel.tolist())
    row = df.loc[df.Parcel == chosen].iloc[0]
    st.subheader(f"{chosen} · {row.branch.title()} depot")
    st.write(f"{row.parcel_category.title()} · {row.delivery_priority} service · {row.distance_km:.1f} km")
    if after:
        st.write(f"{row.vehicle_type.title()} · {row.num_stops_on_route:.0f} stops · {row.driver_experience_months:.0f} months of driver experience")
    for col, (model_name, key) in zip(st.columns(3), keys.items()):
        with col.container(border=True):
            st.write(f"**{model_name}**")
            st.badge("Review" if row[key] else "Routine", color="orange" if row[key] else "green")
            st.caption(f"Late risk rank {row[key+' rank']} of {len(df)} · 1 is highest")
    if after:
        st.info(f"If late, estimated delay is **{row.Minutes} minutes**. Severe delay risk ranks **{row['Severity rank']} of {len(df)}**. These estimates apply to the proposed assignment.")
    else:
        st.info("Switch to After assignment to see severity estimates using driver and route details.")
with st.expander("How to read this demo"):
    st.write("The same simulated bookings are shown for every model. The demo recombines historical parcel and route details and varies distance, weight and value. A routine parcel can still be late. Flag counts cannot tell us which model is most accurate.")
    st.write("Use late risk to find more late parcels overall. Use severity to prioritise long delays. In historical testing the delay estimate was off by about 49 minutes on average among late parcels. Avoid promising customers a specific arrival time.")
