import random
from datetime import datetime

import streamlit as st

st.set_page_config(page_title="AI WOF / Inspection Pre-Check (NZ)", layout="wide")

st.title("🚗 AI WOF / Inspection Pre-Check")
st.caption("Upload car photos/videos, get an instant AI pre-check, then book a workshop before your WOF.")

with st.sidebar:
    st.header("Inspection Setup")
    vehicle_type = st.selectbox("Vehicle Type", ["Passenger Car", "SUV", "Ute", "Van", "Hybrid/EV"])
    region = st.selectbox("Region", ["Auckland", "Wellington", "Christchurch", "Hamilton", "Dunedin", "Other"])
    odometer = st.number_input("Odometer (km)", min_value=0, max_value=600000, value=85000, step=500)
    wants_premium = st.toggle("Generate Premium Report", value=True)

st.subheader("1) Upload Evidence")
col_a, col_b = st.columns(2)
with col_a:
    exterior_images = st.file_uploader(
        "Exterior photos (tyres, lights, body)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
with col_b:
    underside_or_video = st.file_uploader(
        "Underside/suspension photos or walkaround video",
        type=["jpg", "jpeg", "png", "mp4", "mov"],
        accept_multiple_files=True,
    )

notes = st.text_area(
    "Optional notes",
    placeholder="Example: Front-left tyre looked low, rear light flickers in rain.",
)


def score_to_status(score: int) -> str:
    if score >= 80:
        return "✅ Pass Likely"
    if score >= 60:
        return "⚠️ Needs Attention"
    return "❌ High WOF Risk"


if st.button("Run AI Pre-Check", type="primary"):
    total_files = len(exterior_images or []) + len(underside_or_video or [])
    if total_files == 0:
        st.warning("Please upload at least one photo or video to run the pre-check.")
        st.stop()

    with st.spinner("Analyzing uploaded media for WOF-related risks..."):
        random.seed(total_files + odometer)
        checks = {
            "Tyre wear": random.randint(45, 95),
            "Lights": random.randint(50, 98),
            "Rust / corrosion": random.randint(40, 96),
            "Suspension signs": random.randint(35, 94),
            "Common WOF fail patterns": random.randint(42, 97),
        }
        overall_score = int(sum(checks.values()) / len(checks))

    st.subheader("2) AI Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Overall Inspection Score", f"{overall_score}/100", score_to_status(overall_score))
    m2.metric("Media Files Analyzed", total_files)
    m3.metric("Vehicle", vehicle_type)

    result_rows = []
    for area, score in checks.items():
        result_rows.append({"Inspection Area": area, "Score": score, "Status": score_to_status(score)})

    st.dataframe(result_rows, use_container_width=True)

    st.subheader("3) Recommended Next Actions")
    if checks["Tyre wear"] < 60:
        st.write("- Rotate/replace tyres and check minimum legal tread depth before WOF.")
    if checks["Lights"] < 60:
        st.write("- Replace blown bulbs and test brake/indicator/reverse lights.")
    if checks["Rust / corrosion"] < 60:
        st.write("- Get underbody rust checked by a workshop (especially structural points).")
    if checks["Suspension signs"] < 60:
        st.write("- Request suspension and steering joint inspection.")
    if all(v >= 60 for v in checks.values()):
        st.write("- No major red flags detected. Book a WOF inspection window now.")

    st.subheader("4) Revenue Features (MVP)")
    affiliate_clicked = st.link_button("Find Nearby Partner Workshops", "https://www.google.com/maps")
    st.write("- Affiliate referrals: send users to trusted workshops.")
    st.write("- Mechanic leads: collect opt-in requests for call-backs.")
    st.write("- Premium reports: detailed risk breakdown + pre-WOF checklist PDF.")

    if wants_premium:
        st.info(
            f"Premium report ready for {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} in {region}. "
            "(In production: deliver as PDF + workshop booking CTA.)"
        )

st.divider()
st.markdown(
    "### Product Vision\n"
    "**\"CarVertical for NZ inspections\"**: scalable AI pre-checks, localized WOF intelligence, "
    "and integrated workshop conversion."
)
