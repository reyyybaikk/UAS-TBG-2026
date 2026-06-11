# ============================================================
# main_uas_230104040126.py
# UAS Big Data - Smart Hospital Monitoring System
# Nama : M. Reyhan
# NIM  : 230104040126
#
# Pipeline:
# Patient Sensor Data -> Spark Processing -> Parquet Storage -> AI Dataset
# ============================================================

import os
import random
from datetime import datetime, timedelta

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    sum as spark_sum,
    avg,
    hour,
    window,
    date_format,
    to_timestamp,
    desc,
)
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, TimestampType


# ------------------------------------------------------------
# 1. KONFIGURASI DASAR
# ------------------------------------------------------------
ROOMS = ["ICU", "Emergency", "Pharmacy"]
TOTAL_MINUTES = 120
MIN_PATIENT = 5
MAX_PATIENT = 80

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")

PATIENT_TOTAL_PATH = os.path.join(OUTPUT_DIR, "patient_total")
PATIENT_TIME_PATH = os.path.join(OUTPUT_DIR, "patient_time")
ML_DATA_PATH = os.path.join(OUTPUT_DIR, "ml_data")


# ------------------------------------------------------------
# 2. MEMBUAT SPARK SESSION
# ------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("Smart Hospital Monitoring System UAS")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------------------------------
# 3. GENERATE DUMMY DATA SENSOR PASIEN
# ------------------------------------------------------------
def generate_dummy_data():
    """
    Membuat data dummy selama 120 menit untuk 3 ruangan:
    ICU, Emergency, Pharmacy.
    Setiap menit memiliki data patient_count random 5-80.
    """

    random.seed(42)

    # Waktu awal dibuat tetap supaya hasil mudah direproduksi.
    # Data 120 menit berarti dari 08:00 sampai 09:59.
    start_time = datetime(2026, 6, 11, 8, 0, 0)

    data = []

    for minute_index in range(TOTAL_MINUTES):
        current_time = start_time + timedelta(minutes=minute_index)

        for room in ROOMS:
            patient_count = random.randint(MIN_PATIENT, MAX_PATIENT)

            data.append(
                {
                    "timestamp": current_time,
                    "room": room,
                    "patient_count": patient_count,
                }
            )

    return data


schema = StructType(
    [
        StructField("timestamp", TimestampType(), False),
        StructField("room", StringType(), False),
        StructField("patient_count", IntegerType(), False),
    ]
)

dummy_data = generate_dummy_data()
df = spark.createDataFrame(dummy_data, schema=schema)

print("\n================ DATA DUMMY SENSOR PASIEN ================")
df.show(10, truncate=False)
print(f"Jumlah data berhasil dibuat: {df.count()} baris")
print("Keterangan: 120 menit x 3 ruangan = 360 baris")


# ------------------------------------------------------------
# 4. SPARK TRANSFORMATION
# ------------------------------------------------------------

# 4.1 Total pasien per ruangan
patient_total_df = (
    df.groupBy("room")
    .agg(spark_sum("patient_count").alias("total_patient"))
    .orderBy("room")
)

print("\n================ TOTAL PASIEN PER RUANGAN ================")
patient_total_df.show(truncate=False)


# 4.2 Tren pasien per 15 menit
patient_time_df = (
    df.groupBy(
        window(col("timestamp"), "15 minutes"),
        col("room")
    )
    .agg(avg("patient_count").alias("avg_patient_count"))
    .select(
        date_format(col("window.start"), "yyyy-MM-dd HH:mm:ss").alias("time_start"),
        date_format(col("window.end"), "yyyy-MM-dd HH:mm:ss").alias("time_end"),
        col("room"),
        col("avg_patient_count")
    )
    .orderBy("time_start", "room")
)

print("\n================ TREN PASIEN PER 15 MENIT ================")
patient_time_df.show(30, truncate=False)


# 4.3 Dataset AI berbasis jam
# Input AI  : hour
# Output AI : patient_count
ml_data_df = (
    df.withColumn("hour", hour(col("timestamp")))
    .groupBy("room", "hour")
    .agg(avg("patient_count").alias("patient_count"))
    .orderBy("room", "hour")
)

print("\n================ DATASET AI BERBASIS JAM ================")
ml_data_df.show(truncate=False)


# ------------------------------------------------------------
# 5. ANALISIS JAM PASIEN TERTINGGI
# ------------------------------------------------------------
highest_hour_df = (
    ml_data_df
    .orderBy(desc("patient_count"))
)

print("\n================ ANALISIS JAM PASIEN TERTINGGI ================")
highest_hour_df.show(truncate=False)

highest_row = highest_hour_df.first()

print(
    f"Jam pasien tertinggi adalah pukul {highest_row['hour']}:00 "
    f"di ruangan {highest_row['room']} dengan rata-rata "
    f"{highest_row['patient_count']:.2f} pasien."
)


# ------------------------------------------------------------
# 6. SIMPAN KE FORMAT PARQUET
#    Ketentuan:
#    - mode overwrite
#    - absolute path
# ------------------------------------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

patient_total_df.write.mode("overwrite").parquet(PATIENT_TOTAL_PATH)
patient_time_df.write.mode("overwrite").parquet(PATIENT_TIME_PATH)
ml_data_df.write.mode("overwrite").parquet(ML_DATA_PATH)

print("\n================ PARQUET BERHASIL DISIMPAN ================")
print(f"patient_total : {PATIENT_TOTAL_PATH}")
print(f"patient_time  : {PATIENT_TIME_PATH}")
print(f"ml_data       : {ML_DATA_PATH}")

print("\nSilakan screenshot bagian terminal ini sebagai bukti sukses Parquet.")


# ------------------------------------------------------------
# 7. CEK ULANG DATA PARQUET
# ------------------------------------------------------------
print("\n================ CEK DATA DARI PARQUET ================")
spark.read.parquet(PATIENT_TOTAL_PATH).show(truncate=False)
spark.read.parquet(PATIENT_TIME_PATH).show(10, truncate=False)
spark.read.parquet(ML_DATA_PATH).show(truncate=False)


spark.stop()
