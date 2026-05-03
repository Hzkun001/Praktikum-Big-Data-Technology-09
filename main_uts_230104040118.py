from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, sum as _sum, hour
from datetime import datetime, timedelta
import os
import shutil
import random

# =========================
# PATH (ABSOLUTE)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# =========================
# INIT SPARK (WAJIB ADA CONFIG)
# =========================
spark = SparkSession.builder \
    .appName("UTS BigData Processing") \
    .config("spark.sql.parquet.compression.codec", "snappy") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("🚀 Spark Ready - Memulai Pemrosesan...")

# =========================
# PREPARE OUTPUT FOLDER
# =========================
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# GENERATE DATA
# =========================
locations = ["AreaA", "AreaB", "AreaC"]
start_time = datetime(2026, 1, 1, 7, 0)

sensor_data = []
for i in range(100):
    for loc in locations:
        sensor_data.append((
            start_time + timedelta(minutes=i),
            loc,
            random.randint(10, 100)
        ))
if 7 <= (start_time.hour) <= 9:
    value = random.randint(80, 150)  # pagi ramai
elif 17 <= (start_time.hour) <= 19:
    value = random.randint(90, 160)  # sore ramai
else:
    value = random.randint(10, 50)

sensor_df = spark.createDataFrame(
    sensor_data,
    ["timestamp", "location", "vehicle_count"]
)

# =========================
# PROCESSING LOGIC
# =========================

# 1. Total kendaraan
traffic_df = sensor_df.groupBy("location").agg(
    _sum("vehicle_count").alias("total_vehicle")
)

# 2. Tren waktu
traffic_time_df = sensor_df.groupBy(
    window("timestamp", "10 minutes"),
    "location"
).agg(_sum("vehicle_count").alias("total_vehicle"))

# 3. Data AI
ml_df = sensor_df.withColumn("hour", hour(col("timestamp")))

# =========================
# SAVE PARQUET (SESUAI MODUL)
# =========================
def save_data(df, folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    print(f"📁 Menyimpan data ke: {path}")
    df.write.mode("overwrite").parquet(path)

try:
    save_data(traffic_df, "traffic")
    save_data(traffic_time_df, "traffic_time")
    save_data(ml_df, "ml_data")
    print("\n✅ SEMUA DATA BERHASIL DISIMPAN")
except Exception as e:
    print(f"\n❌ ERROR SAAT MENULIS DATA: {str(e)}")

# =========================
# STOP SPARK
# =========================
spark.stop()
print("🛑 Spark Session Closed")