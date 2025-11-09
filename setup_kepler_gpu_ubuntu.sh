#!/bin/bash
set -e

echo "🚀 Bắt đầu cài đặt môi trường Kepler Demo (Ubuntu + GPU)..."

# === 1. Cập nhật hệ thống ===
sudo apt update && sudo apt upgrade -y

# === 2. Cài các gói cơ bản ===
sudo apt install -y build-essential curl wget git python3 python3-venv python3-pip \
                   unzip zstd libpq-dev postgresql postgresql-contrib \
                   postgresql-server-dev-all

# === 3. Cài PostgreSQL & extension pg_hint_plan ===
PG_VER=$(pg_config --version | awk '{print $2}' | cut -d'.' -f1)
echo "👉 PostgreSQL version detected: $PG_VER"

sudo apt install -y postgresql-${PG_VER}-pg-hint-plan || true

sudo -u postgres psql -c "CREATE USER kepler_user WITH PASSWORD '12345';" || true
sudo -u postgres psql -c "CREATE DATABASE kepler_stack OWNER kepler_user;" || true
sudo -u postgres psql -d kepler_stack -c "CREATE EXTENSION IF NOT EXISTS pg_hint_plan;" || true

# === 4. Tạo môi trường Python ảo ===
echo "🐍 Creating Python virtual environment..."
python3 -m venv kepler-env
source kepler-env/bin/activate

# === 5. Cài TensorFlow GPU & dependencies ===
echo "⚙️ Installing Python dependencies..."
pip install --upgrade pip setuptools wheel
pip install tensorflow==2.15.0 tensorflow-probability==0.23.0
pip install psycopg2-binary pandas numpy scikit-learn tqdm absl-py matplotlib

# === 6. Tạo cấu trúc thư mục dự án ===
mkdir -p queries artifacts

# === 7. Tải Stack dataset & query workload (tùy chọn) ===
read -p "📦 Bạn có muốn tải Stack dataset (~3GB)? (y/n): " yn
case $yn in
  [Yy]* ) 
    echo "Tải Stack dataset..."
    wget -q https://www.dropbox.com/s/55bxfhilcu19i33/so_pg13?dl=1 -O so_pg13.tar
    sudo mkdir -p /var/lib/postgresql/${PG_VER}/main/stack
    sudo tar -xvf so_pg13.tar -C /var/lib/postgresql/${PG_VER}/main/stack
    echo "✅ Dataset giải nén vào /var/lib/postgresql/${PG_VER}/main/stack"
    ;;
  * ) echo "⏭ Bỏ qua tải dataset";;
esac

echo "Tải query workload (so_queries)..."
wget -q https://rmarcus.info/so_queries.tar.zst -O so_queries.tar.zst || true
tar --use-compress-program=unzstd -xvf so_queries.tar.zst -C queries/ || true

# === 8. Kết thúc ===
echo ""
echo "✅ Hoàn tất cài đặt môi trường Kepler Demo!"
echo "📂 Bạn có thể chạy:"
echo "   source kepler-env/bin/activate"
echo "   python3 00_generate_candidates.py"
