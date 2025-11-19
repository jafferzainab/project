# app.py
import streamlit as st
import pandas as pd
import datetime
import hashlib
from io import BytesIO

# Optional ML imports (kept but safe-guarded)
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    import numpy as np
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

# Optional SQLAlchemy (kept but safe-guarded)
try:
    from sqlalchemy import create_engine
    SQL_AVAILABLE = True
except Exception:
    SQL_AVAILABLE = False

st.set_page_config(page_title="Smart Dialysis - Full App", layout="wide")

# ---------------------------
# Small CSS for nicer UI
# ---------------------------
st.markdown(
    """
    <style>
    .stApp { font-family: sans-serif; }
    .card { padding:12px; border-radius:10px; box-shadow: 0 1px 3px rgba(0,0,0,0.12); background: #ffffff; }
    .big-metric .stMetric > div { font-size: 20px; }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# Simple auth (demo)
# ---------------------------
USERS = {
    "admin": {"password_hash": hashlib.sha256("adminpass".encode()).hexdigest(), "role": "Admin"},
    "nurse": {"password_hash": hashlib.sha256("nursepass".encode()).hexdigest(), "role": "Nurse"},
}


def check_login(username: str, password: str) -> bool:
    if username in USERS:
        return USERS[username]["password_hash"] == hashlib.sha256(password.encode()).hexdigest()
    return False


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user = None

# ---------------------------
# DataFrame in session_state
# ---------------------------
DEFAULT_COLUMNS = [
    "Patient ID", "Name", "Age", "Gender", "Date",
    "Pre Weight", "Post Weight",
    "BP Sys", "BP Dia",
    "Heparin", "Dialyzer", "Duration", "UF Rate",
    "Complications",
    "Blood Flow", "Dialysate Flow", "TMP", "Conductivity", "Temperature",
    "BP_Risk", "ML_Risk"
]

if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame(columns=DEFAULT_COLUMNS)

# ---------------------------
# Helper functions
# ---------------------------
def append_row(df: pd.DataFrame, row: dict) -> pd.DataFrame:
    """Append a row (dict) to a dataframe in a pandas >=2.0 safe way."""
    df.loc[len(df)] = row
    return df


def save_to_excel(df: pd.DataFrame, filename="dialysis_data.xlsx") -> BytesIO:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="records")
    buffer.seek(0)
    return buffer


def save_to_mysql(df: pd.DataFrame, url: str, table_name="dialysis_records"):
    if not SQL_AVAILABLE:
        raise RuntimeError("SQLAlchemy not available")
    engine = create_engine(url)
    df.to_sql(table_name, engine, if_exists="append", index=False)


def rule_based_risk(bp_sys, bp_dia, tmp, uf_rate, weight_loss):
    if bp_sys < 90 or bp_dia < 60:
        return "High"
    if (bp_sys < 105 and bp_sys >= 90) or tmp > 200 or uf_rate > 3000 or weight_loss > 3.5:
        return "Medium"
    return "Low"


# ---------------------------
# Sidebar: Login / options / navigation
# ---------------------------
with st.sidebar:
    st.title("🔐 Login")
    if not st.session_state.logged_in:
        uname = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        if st.button("Login"):
            if check_login(uname, pwd):
                st.session_state.logged_in = True
                st.session_state.user = uname
                st.success(f"Logged in as {uname} ({USERS[uname]['role']})")
            else:
                st.error("Invalid credentials (try admin/adminpass or nurse/nursepass).")
        st.info("Demo credentials: admin/adminpass, nurse/nursepass")
    else:
        st.success(f"User: {st.session_state.user} ({USERS[st.session_state.user]['role']})")
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.experimental_rerun()

    st.markdown("---")
    st.write("💾 Save options")
    save_mode = st.selectbox("Save to", ["Excel (default)", "MySQL (optional)"])
    mysql_url = ""
    if save_mode == "MySQL (optional)":
        st.write("Enter MySQL connection (SQLAlchemy URL):")
        st.info("Example: mysql+pymysql://user:pass@localhost:3306/dbname")
        mysql_url = st.text_input("SQLAlchemy URL", value="")
        if not SQL_AVAILABLE:
            st.warning("SQLAlchemy/pymysql not installed — install requirements to enable MySQL.")

    st.markdown("---")
    st.write("🧠 AI & ML")
    use_ml = st.checkbox("Enable ML predictor (train on synthetic data)", value=False)
    if use_ml and not ML_AVAILABLE:
        st.warning("scikit-learn not installed; ML disabled.")
        use_ml = False

    st.markdown("---")
    st.write("📂 Navigation")
    page = st.radio("", ["Dashboard", "Add Entry", "Session Entry", "Patient Profile", "Admin"])

# Require login for the rest of the app
if not st.session_state.logged_in:
    st.title("Welcome to Smart Dialysis Monitoring")
    st.write("Please login from the sidebar to continue.")
    st.stop()

# ---------------------------
# Optional: train a small ML model on synthetic data (for demo)
# ---------------------------
ML_MODEL = None
if use_ml and ML_AVAILABLE:
    import numpy as np
    rng = np.random.RandomState(1)
    N = 1200
    bp_sys = rng.normal(130, 15, N).astype(int)
    bp_dia = rng.normal(80, 10, N).astype(int)
    tmp = rng.normal(120, 30, N).astype(int)
    uf = rng.normal(1500, 800, N).astype(int)
    weight_loss = rng.normal(2.0, 1.0, N)

    label = []
    for s, d, t, u, w in zip(bp_sys, bp_dia, tmp, uf, weight_loss):
        if s < 90 or d < 60:
            label.append(2)
        elif (s < 105) or t > 200 or u > 3000 or w > 3.5:
            label.append(1)
        else:
            label.append(0)

    X = np.vstack([bp_sys, bp_dia, tmp, uf, weight_loss]).T
    y = np.array(label)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    ML_MODEL = model

# ---------------------------
# Page: Dashboard
# ---------------------------
if page == "Dashboard":
    st.title("📊 Dashboard - Overview")
    df = st.session_state.df.copy()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", int(df["Patient ID"].nunique()) if not df.empty else 0)
    c2.metric("Sessions", len(df))
    c3.metric("Avg UF Rate", round(df["UF Rate"].mean(), 2) if not df.empty else 0)
    c4.metric("Avg TMP", round(df["TMP"].mean(), 2) if not df.empty else 0)

    st.markdown("---")
    if df.empty:
        st.info("No records yet. Add session entries.")
    else:
        st.subheader("Recent Sessions")
        st.dataframe(df.tail(10), use_container_width=True)

        st.subheader("Trends")
        # Safely convert Date to datetime if possible
        if "Date" in df.columns:
            try:
                df["Date"] = pd.to_datetime(df["Date"])
            except Exception:
                pass

        patient_list = df["Name"].dropna().unique().tolist()
        sel = st.selectbox("Choose patient (for mini-trends)", options=["--All--"] + patient_list)
        if sel == "--All--":
            cols_for_chart = [c for c in ["BP Sys", "BP Dia", "UF Rate", "TMP"] if c in df.columns]
            if cols_for_chart:
                st.line_chart(df[cols_for_chart].fillna(0))
        else:
            sub = df[df["Name"] == sel]
            if sub.empty:
                st.warning("No data for selected patient.")
            else:
                sub = sub.sort_values("Date")
                chart_cols = [c for c in ["BP Sys", "BP Dia", "UF Rate", "TMP"] if c in sub.columns]
                if chart_cols:
                    st.line_chart(sub.set_index("Date")[chart_cols])

    st.markdown("---")
    st.write("Export / Save options:")
    cols = st.columns([1, 1, 1])
    if cols[0].button("Download Excel"):
        buffer = save_to_excel(st.session_state.df)
        cols[0].download_button("Download .xlsx", buffer, file_name="dialysis_data.xlsx")
    if save_mode == "MySQL (optional)" and mysql_url.strip() != "":
        if cols[1].button("Save all to MySQL"):
            try:
                save_to_mysql(st.session_state.df, mysql_url)
                st.success("Saved to MySQL (append).")
            except Exception as e:
                st.error(f"MySQL save failed: {e}")
    if cols[2].button("Clear all records"):
        st.session_state.df = st.session_state.df.iloc[0:0]
        st.experimental_rerun()

# ---------------------------
# Page: Add Entry (patient minimal info)
# ---------------------------
elif page == "Add Entry":
    st.title("➕ Add Patient Basic Info (no session)")
    with st.form("add_patient"):
        pid = st.text_input("Patient ID")
        name = st.text_input("Name")
        age = st.number_input("Age", 1, 120, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        pre_weight = st.number_input("Pre-dialysis Weight (kg)", 1.0, value=60.0)
        date = st.date_input("Date", datetime.date.today())
        submit = st.form_submit_button("Add Patient Record")

    if submit:
        new = {
            "Patient ID": pid,
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Date": date,
            "Pre Weight": pre_weight,
            "Post Weight": None,
            "BP Sys": None,
            "BP Dia": None,
            "Heparin": None,
            "Dialyzer": None,
            "Duration": None,
            "UF Rate": None,
            "Complications": None,
            "Blood Flow": None,
            "Dialysate Flow": None,
            "TMP": None,
            "Conductivity": None,
            "Temperature": None,
            "BP_Risk": None,
            "ML_Risk": None,
        }
        st.session_state.df = append_row(st.session_state.df, new)
        st.success("Patient basic record added.")

# ---------------------------
# Page: Session Entry (full inputs)
# ---------------------------
elif page == "Session Entry":
    st.title("🩺 Add Dialysis Session & Machine Vitals")
    with st.form("session"):
        pid = st.text_input("Patient ID")
        name = st.text_input("Patient Name")
        age = st.number_input("Age", 1, 120, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        date = st.date_input("Session Date", datetime.date.today())

        st.markdown("### Dialysis session inputs")
        bp_sys = st.number_input("BP Systolic", 50, 250, value=120)
        bp_dia = st.number_input("BP Diastolic", 30, 150, value=80)
        heparin = st.number_input("Heparin (ml)", 0.0, value=0.0)
        dialyzer = st.selectbox("Dialyzer type", ["High Flux", "Low Flux"])
        duration = st.slider("Duration (hrs)", 1.0, 6.0, 4.0)
        uf_rate = st.number_input("UF rate (ml/hr)", 0, value=1500)
        pre_weight = st.number_input("Pre-weight (kg)", 30.0, value=60.0)
        post_weight = st.number_input("Post-weight (kg)", 25.0, value=59.0)
        complications = st.text_area("Complications")

        st.markdown("### Machine vitals")
        blood_flow = st.number_input("Blood flow (ml/min)", 100, 500, value=300)
        dialysate_flow = st.number_input("Dialysate flow (ml/min)", 300, 900, value=600)
        tmp = st.number_input("TMP", 50, 300, value=120)
        conductivity = st.number_input("Conductivity", 12.0, 16.0, step=0.1, value=13.5)
        temperature = st.number_input("Temperature (°C)", 34.0, 37.0, step=0.1, value=36.5)

        submit_session = st.form_submit_button("Save Session")

    if submit_session:
        weight_loss = pre_weight - post_weight
        bp_risk = rule_based_risk(bp_sys, bp_dia, tmp, uf_rate, weight_loss)
        ml_risk = None
        if ML_MODEL is not None:
            import numpy as np
            x = np.array([[bp_sys, bp_dia, tmp, uf_rate, weight_loss]])
            pred = ML_MODEL.predict(x)[0]
            ml_risk = {0: "Low", 1: "Medium", 2: "High"}.get(pred, "Unknown")

        new = {
            "Patient ID": pid,
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Date": date,
            "Pre Weight": pre_weight,
            "Post Weight": post_weight,
            "BP Sys": bp_sys,
            "BP Dia": bp_dia,
            "Heparin": heparin,
            "Dialyzer": dialyzer,
            "Duration": duration,
            "UF Rate": uf_rate,
            "Complications": complications,
            "Blood Flow": blood_flow,
            "Dialysate Flow": dialysate_flow,
            "TMP": tmp,
            "Conductivity": conductivity,
            "Temperature": temperature,
            "BP_Risk": bp_risk,
            "ML_Risk": ml_risk,
        }

        st.session_state.df = append_row(st.session_state.df, new)
        st.success("Session saved.")

        st.subheader("Alerts")
        if bp_risk == "High" or ml_risk == "High":
            st.error("🚨 HIGH RISK detected. Immediate attention required.")
        elif bp_risk == "Medium" or ml_risk == "Medium":
            st.warning("⚠️ Medium risk — monitor.")
        else:
            st.success("✔ Vitals look okay.")

# ---------------------------
# Page: Patient Profile
# ---------------------------
elif page == "Patient Profile":
    st.title("👨‍⚕️ Patient Profile & History")
    df = st.session_state.df
    if df.empty:
        st.info("No records. Add sessions first.")
    else:
        pid_list = df["Patient ID"].fillna("").unique().tolist()
        pid_sel = st.selectbox("Select Patient ID", options=["--Select--"] + pid_list)
        if pid_sel and pid_sel != "--Select--":
            sub = df[df["Patient ID"] == pid_sel].sort_values(by="Date")
            if sub.empty:
                st.warning("No records for this patient.")
            else:
                st.subheader(f"Summary for {pid_sel} ({sub['Name'].iloc[0]})")
                last = sub.iloc[-1]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Last BP", f"{int(last['BP Sys'])}/{int(last['BP Dia'])}" if pd.notna(last["BP Sys"]) and pd.notna(last["BP Dia"]) else "N/A")
                c2.metric("Last UF Rate", last["UF Rate"] if pd.notna(last["UF Rate"]) else "N/A")
                c3.metric("Last TMP", last["TMP"] if pd.notna(last["TMP"]) else "N/A")
                weight_loss = round((last["Pre Weight"] - last["Post Weight"]) if pd.notna(last["Pre Weight"]) and pd.notna(last["Post Weight"]) else 0, 2)
                c4.metric("Last Weight Loss", weight_loss)

                st.markdown("### BP Trend")
                try:
                    st.line_chart(sub[["Date", "BP Sys", "BP Dia"]].set_index("Date"))
                except Exception:
                    st.line_chart(sub[["BP Sys", "BP Dia"]].fillna(0))

                st.markdown("### Weight Trend")
                if "Pre Weight" in sub.columns and "Post Weight" in sub.columns:
                    try:
                        wt = sub[["Date", "Pre Weight", "Post Weight"]].set_index("Date")
                        st.line_chart(wt)
                    except Exception:
                        st.line_chart(sub[["Pre Weight", "Post Weight"]].fillna(0))

                st.markdown("### Session Table")
                st.dataframe(sub, use_container_width=True)

                csv = sub.to_csv(index=False).encode("utf-8")
                st.download_button("Download patient CSV", csv, file_name=f"{pid_sel}_records.csv")

# ---------------------------
# Page: Admin
# ---------------------------
elif page == "Admin":
    st.title("🧾 Admin Panel")
    st.write("Only Admins should use these controls.")
    role = USERS[st.session_state.user]["role"]
    if role != "Admin":
        st.warning("You are not an Admin. Limited view.")

    st.subheader("Current data sample")
    st.write(st.session_state.df.tail(10))

    if ML_MODEL is not None:
        st.subheader("ML Model info (trained on synthetic data)")
        st.write("Model:", ML_MODEL.__class__.__name__)
        st.write("Note: trained on synthetic examples for demo purposes.")

    st.markdown("---")
    st.write("⚠️ Danger zone")
    if st.button("Clear all data (Admin only)"):
        if role == "Admin":
            st.session_state.df = st.session_state.df.iloc[0:0]
            st.success("All records cleared.")
        else:
            st.error("Only Admin can clear data.")










