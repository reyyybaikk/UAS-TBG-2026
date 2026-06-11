# ============================================================
# dashboard_230104040126.py
# UAS Big Data - Smart Hospital Monitoring System
# Nama : M. Reyhan
# NIM  : 230104040126
#
# Dashboard:
# - Sidebar filter ruangan
# - KPI total pasien
# - Grafik tren pasien
# - Prediksi jumlah pasien berdasarkan jam
# - Machine Learning: Linear Regression
# ============================================================

import os

import pandas as pd
import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression


# ------------------------------------------------------------
# 1. KONFIGURASI PATH ABSOLUTE
# ------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")

PATIENT_TOTAL_PATH = os.path.join(OUTPUT_DIR, "patient_total")
PATIENT_TIME_PATH = os.path.join(OUTPUT_DIR, "patient_time")
ML_DATA_PATH = os.path.join(OUTPUT_DIR, "ml_data")


# ------------------------------------------------------------
# 2. KONFIGURASI HALAMAN STREAMLIT
# ------------------------------------------------------------
st.set_page_config(
    page_title="Smart Hospital Monitoring System",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Smart Hospital Monitoring System")
st.write(
    "Dashboard UAS Big Data untuk memantau kepadatan pasien "
    "berdasarkan data sensor IoT rumah sakit."
)


# ------------------------------------------------------------
# 3. MEMBUAT SPARK SESSION
# ------------------------------------------------------------
@st.cache_resource
def create_spark_session():
    spark = (
        SparkSession.builder
        .appName("Smart Hospital Dashboard UAS")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


spark = create_spark_session()


# ------------------------------------------------------------
# 4. LOAD DATA PARQUET
# ------------------------------------------------------------
@st.cache_data
def load_data():
    patient_total_sdf = spark.read.parquet(PATIENT_TOTAL_PATH)
    patient_time_sdf = spark.read.parquet(PATIENT_TIME_PATH)
    ml_data_sdf = spark.read.parquet(ML_DATA_PATH)

    patient_total_pdf = patient_total_sdf.toPandas()
    patient_time_pdf = patient_time_sdf.toPandas()
    ml_data_pdf = ml_data_sdf.toPandas()

    return patient_total_pdf, patient_time_pdf, ml_data_pdf


try:
    patient_total_df, patient_time_df, ml_data_df = load_data()
except Exception as e:
    st.error("Data Parquet belum ditemukan.")
    st.info("Jalankan terlebih dahulu: python main_uas_230104040126.py")
    st.exception(e)
    st.stop()


# ------------------------------------------------------------
# 5. SIDEBAR FILTER RUANGAN
# ------------------------------------------------------------
rooms = sorted(ml_data_df["room"].unique().tolist())

st.sidebar.header("Filter Dashboard")
selected_room = st.sidebar.selectbox(
    "Pilih Ruangan",
    rooms
)

selected_hour = st.sidebar.slider(
    "Pilih Jam untuk Prediksi",
    min_value=0,
    max_value=23,
    value=9
)


# ------------------------------------------------------------
# 6. FILTER DATA BERDASARKAN RUANGAN
# ------------------------------------------------------------
filtered_total_df = patient_total_df[
    patient_total_df["room"] == selected_room
]

filtered_time_df = patient_time_df[
    patient_time_df["room"] == selected_room
].copy()

filtered_ml_df = ml_data_df[
    ml_data_df["room"] == selected_room
].copy()

filtered_time_df["time_start"] = pd.to_datetime(filtered_time_df["time_start"])


# ------------------------------------------------------------
# 7. KPI TOTAL PASIEN
# ------------------------------------------------------------
total_patient = int(filtered_total_df["total_patient"].iloc[0])
avg_patient = float(filtered_ml_df["patient_count"].mean())
highest_patient = float(filtered_ml_df["patient_count"].max())

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label=f"Total Pasien - {selected_room}",
        value=f"{total_patient:,}"
    )

with col2:
    st.metric(
        label="Rata-rata Pasien per Jam",
        value=f"{avg_patient:.2f}"
    )

with col3:
    st.metric(
        label="Rata-rata Tertinggi per Jam",
        value=f"{highest_patient:.2f}"
    )


# ------------------------------------------------------------
# 8. GRAFIK TREN PASIEN PER 15 MENIT
# ------------------------------------------------------------
st.subheader(f"📈 Grafik Tren Pasien per 15 Menit - {selected_room}")

chart_df = filtered_time_df.set_index("time_start")[["avg_patient_count"]]

st.line_chart(chart_df)

with st.expander("Lihat Data Tren Pasien per 15 Menit"):
    st.dataframe(filtered_time_df, use_container_width=True)


# ------------------------------------------------------------
# 9. MACHINE LEARNING - LINEAR REGRESSION
# ------------------------------------------------------------
st.subheader("🤖 Prediksi Jumlah Pasien Berdasarkan Jam")

# Dataset training dari Parquet ml_data
ml_train_sdf = spark.createDataFrame(filtered_ml_df)

assembler = VectorAssembler(
    inputCols=["hour"],
    outputCol="features"
)

training_data = assembler.transform(ml_train_sdf).select(
    "features",
    "patient_count"
)

lr = LinearRegression(
    featuresCol="features",
    labelCol="patient_count"
)

model = lr.fit(training_data)

# Data input prediksi
predict_pdf = pd.DataFrame(
    {
        "hour": [selected_hour]
    }
)

predict_sdf = spark.createDataFrame(predict_pdf)
predict_data = assembler.transform(predict_sdf)

prediction = model.transform(predict_data)
prediction_value = prediction.select("prediction").first()["prediction"]

# Agar prediksi tidak tampil negatif atau terlalu aneh
prediction_value = max(0, prediction_value)

st.success(
    f"Prediksi jumlah pasien di ruangan {selected_room} "
    f"pada pukul {selected_hour}:00 adalah sekitar "
    f"{prediction_value:.2f} pasien."
)

col4, col5 = st.columns(2)

with col4:
    st.write("Dataset AI berbasis jam:")
    st.dataframe(filtered_ml_df, use_container_width=True)

with col5:
    st.write("Parameter Model Linear Regression:")
    st.write(f"Koefisien: {model.coefficients[0]:.4f}")
    st.write(f"Intercept: {model.intercept:.4f}")


# ------------------------------------------------------------
# 10. ANALISIS JAM PASIEN TERTINGGI
# ------------------------------------------------------------
st.subheader("🕒 Analisis Jam Pasien Tertinggi")

highest_row = filtered_ml_df.sort_values(
    by="patient_count",
    ascending=False
).iloc[0]

st.info(
    f"Pada ruangan {selected_room}, jam dengan rata-rata pasien tertinggi "
    f"adalah pukul {int(highest_row['hour'])}:00 "
    f"dengan rata-rata {highest_row['patient_count']:.2f} pasien."
)

st.write(
    "Analisis ini menunjukkan jam layanan dengan kepadatan tertinggi. "
    "Informasi tersebut dapat membantu rumah sakit dalam mengatur jumlah "
    "tenaga medis, kesiapan ruangan, dan distribusi pelayanan pasien."
)


# ------------------------------------------------------------
# 11. TABEL DATA LENGKAP
# ------------------------------------------------------------
st.subheader("📁 Data Output Parquet")

tab1, tab2, tab3 = st.tabs(
    [
        "Total Pasien",
        "Tren 15 Menit",
        "Dataset AI"
    ]
)

with tab1:
    st.dataframe(patient_total_df, use_container_width=True)

with tab2:
    st.dataframe(patient_time_df, use_container_width=True)

with tab3:
    st.dataframe(ml_data_df, use_container_width=True)
