import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Page Config & Dark-Mode Custom CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Mobile Showcase & Smart Recommender",
    page_icon="📱",
    layout="wide"
)

st.markdown("""
<style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0ea5e9 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }
    .hero-sub {
        font-size: 1.08rem;
        color: #e2e8f0;
        max-width: 760px;
    }
    .phone-card {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 1.15rem;
        color: #f9fafb;
        margin-top: 0.4rem;
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-block;
        background-color: #0284c7;
        color: white;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .spec-line {
        font-size: 0.9rem;
        color: #cbd5e1;
        margin: 0.15rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Local Image Paths (img1.png - img5.png)
# ---------------------------------------------------------
HERO_IMAGE = "images/img1.png"
PHONE_IMAGES = [
    "images/img2.png",
    "images/img3.png",
    "images/img4.png",
    "images/img5.png",
]

# ---------------------------------------------------------
# Load, Clean & Scale Data (PJ1 Logic)
# ---------------------------------------------------------
@st.cache_data
def load_and_clean_data(path="sic_mobile_spec_PJ1.xlsx"):
    df = pd.read_excel(path)

    # Clean price
    df["price_clean"] = (
        df["price"].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    # Clean storage to GB
    def clean_storage(val):
        s = str(val).strip().upper()
        if "TB" in s:
            return float(s.replace("TB", "").strip()) * 1024
        return float(s.replace("GB", "").strip())

    df["storage_gb"] = df["storage"].apply(clean_storage)

    # Clean processor text
    df["processor_clean"] = (
        df["processor"].astype(str)
        .str.replace("Processor", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("Heilo", "Helio", regex=False)
        .str.strip()
    )

    # Ensure numeric columns are numeric
    for col in ["rating", "camera", "display_size", "battery", "ram", "weight"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Min-Max Scaling (0 to 1)
    def min_max_scale(series, flip=False):
        scaled = (series - series.min()) / (series.max() - series.min())
        return 1 - scaled if flip else scaled

    df["s_rating"] = min_max_scale(df["rating"])
    df["s_camera"] = min_max_scale(df["camera"])
    df["s_display"] = min_max_scale(df["display_size"])
    df["s_battery"] = min_max_scale(df["battery"])
    df["s_storage"] = min_max_scale(df["storage_gb"])
    df["s_ram"] = min_max_scale(df["ram"])
    df["s_price"] = min_max_scale(df["price_clean"], flip=True)
    df["s_weight"] = min_max_scale(df["weight"], flip=True)

    return df

PERSONA_WEIGHTS = {
    "Student": {
        "s_price": 0.35, "s_battery": 0.25, "s_rating": 0.15,
        "s_storage": 0.10, "s_ram": 0.10, "s_camera": 0.05,
        "s_display": 0.00, "s_weight": 0.00
    },
    "Creator": {
        "s_camera": 0.35, "s_storage": 0.20, "s_display": 0.15,
        "s_ram": 0.10, "s_battery": 0.10, "s_rating": 0.10,
        "s_price": 0.00, "s_weight": 0.00
    },
    "Gaming": {
        "s_ram": 0.30, "s_battery": 0.25, "s_display": 0.20,
        "s_storage": 0.15, "s_rating": 0.10, "s_camera": 0.00,
        "s_price": 0.00, "s_weight": 0.00
    },
    "Business_Professional": {
        "s_battery": 0.25, "s_rating": 0.25, "s_storage": 0.15,
        "s_ram": 0.15, "s_weight": 0.10, "s_display": 0.10,
        "s_camera": 0.00, "s_price": 0.00
    },
    "Senior": {
        "s_price": 0.25, "s_battery": 0.25, "s_display": 0.20,
        "s_weight": 0.15, "s_rating": 0.15, "s_camera": 0.00,
        "s_storage": 0.00, "s_ram": 0.00
    }
}

df = load_and_clean_data()

def recommend_phones(persona, min_price, max_price, top_k=5):
    weights = PERSONA_WEIGHTS[persona]
    filtered = df[(df["price_clean"] >= min_price) & (df["price_clean"] <= max_price)].copy()
    if filtered.empty:
        return filtered
    score = np.zeros(len(filtered))
    for col, w in weights.items():
        score += filtered[col].values * w
    filtered["Score"] = np.round(score * 100, 1)
    return filtered.sort_values(by=["Score", "rating"], ascending=[False, False]).head(top_k)

# ---------------------------------------------------------
# Sidebar Navigation & Controls
# ---------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Landing Page (PJ4)", "Smart Recommender (PJ1)"])

st.sidebar.markdown("---")
st.sidebar.subheader("Recommender Filters")
persona = st.sidebar.selectbox("Select Buyer Persona", list(PERSONA_WEIGHTS.keys()))
min_p, max_p = int(df["price_clean"].min()), int(df["price_clean"].max())
price_range = st.sidebar.slider("Price Range ($)", min_value=0, max_value=max_p, value=(0, max_p), step=10)
top_k = st.sidebar.slider("Top K Phones", min_value=3, max_value=10, value=5)

# ---------------------------------------------------------
# Page 1: Landing Page (PJ4 Style)
# ---------------------------------------------------------
if page == "Landing Page (PJ4)":
    st.markdown("""
    <div class="hero-box">
        <div class="hero-title">Find the Phone Built for Your Life.</div>
        <div class="hero-sub">
            Most stores only let you filter by price and RAM. We analyze 413 smartphones using
            Min-Max normalization and lifestyle weights to match Students, Gamers, Creators,
            Business Professionals, and Seniors with their ideal device.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Display Hero Banner Image (img1.png)
    if os.path.exists(HERO_IMAGE):
        st.image(HERO_IMAGE, use_container_width=True)
    else:
        st.info(f"Add your hero banner image at `{HERO_IMAGE}` to display it here.")

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Phones Analyzed", f"{len(df)}")
    col2.metric("Buyer Personas", f"{len(PERSONA_WEIGHTS)}")
    col3.metric("Price Range", f"${min_p} – ${max_p}")

    st.markdown("### Flagship Spotlight")
    spotlight = recommend_phones(persona, price_range[0], price_range[1], top_k=4)
    if not spotlight.empty:
        cols = st.columns(len(spotlight))
        for idx, (_, row) in enumerate(spotlight.iterrows()):
            with cols[idx]:
                img_path = PHONE_IMAGES[idx % len(PHONE_IMAGES)]
                if os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)
                st.markdown(f"""
                <div class="phone-card">
                    <span class="badge">#{idx+1} for {persona} • Score {row['Score']}</span>
                    <h4>{row['name']}</h4>
                    <p class="spec-line"><b>Price:</b> ${row['price_clean']:.0f} &nbsp;|&nbsp; <b>Rating:</b> {row['rating']} ⭐</p>
                    <p class="spec-line"><b>RAM/Storage:</b> {int(row['ram'])} GB / {int(row['storage_gb'])} GB</p>
                    <p class="spec-line"><b>Battery:</b> {int(row['battery'])} mAh &nbsp;|&nbsp; <b>Camera:</b> {int(row['camera'])} MP</p>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.warning("No phones found in the selected price range. Adjust the slider in the sidebar.")

    st.markdown("### Product Highlights & Detailed Specs")
    if not spotlight.empty:
        st.dataframe(
            spotlight[["name", "price_clean", "rating", "ram", "storage_gb", "battery", "camera", "display_size", "processor_clean", "Score"]]
            .rename(columns={
                "name": "Model", "price_clean": "Price ($)", "rating": "Rating",
                "ram": "RAM (GB)", "storage_gb": "Storage (GB)", "battery": "Battery (mAh)",
                "camera": "Camera (MP)", "display_size": "Display (in)", "processor_clean": "Processor"
            }),
            use_container_width=True,
            hide_index=True
        )

# ---------------------------------------------------------
# Page 2: Interactive Recommender (PJ1 Style)
# ---------------------------------------------------------
else:
    st.title("Smart Mobile Recommender")
    st.write(f"Showing the **Top {top_k}** phones for **{persona}** between **${price_range[0]}** and **${price_range[1]}**.")

    results = recommend_phones(persona, price_range[0], price_range[1], top_k)

    if results.empty:
        st.warning("No phones found in that price range. Try widening the price slider.")
    else:
        display_df = results[["name", "price_clean", "rating", "ram", "storage_gb", "battery", "camera", "Score"]].copy()
        display_df.columns = ["Name", "Price ($)", "Rating", "RAM (GB)", "Storage (GB)", "Battery (mAh)", "Camera (MP)", "Score"]
        display_df.insert(0, "Rank", range(1, len(display_df) + 1))
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"Top {len(results)} Scores ({persona})")
            fig1, ax1 = plt.subplots(figsize=(7, max(3.5, len(results) * 0.6)))
            ax1.barh(display_df["Name"][::-1], display_df["Score"][::-1], color="#0ea5e9")
            ax1.set_xlabel("Weighted Score (0 - 100)")
            ax1.set_xlim(0, 100)
            for idx, val in enumerate(display_df["Score"][::-1]):
                ax1.text(val + 1, idx, f"{val}", va="center")
            plt.tight_layout()
            st.pyplot(fig1)

        with c2:
            st.subheader(f"Weights Used for {persona}")
            weights = {k.replace("s_", "").title(): v * 100 for k, v in PERSONA_WEIGHTS[persona].items() if v > 0}
            fig2, ax2 = plt.subplots(figsize=(7, 3.8))
            ax2.bar(weights.keys(), weights.values(), color="#10b981")
            ax2.set_ylabel("Weight (%)")
            ax2.set_ylim(0, 45)
            for idx, (k, v) in enumerate(weights.items()):
                ax2.text(idx, v + 1, f"{v:.0f}%", ha="center")
            plt.tight_layout()
            st.pyplot(fig2)