FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV FLASK_APP=app.py

WORKDIR /app

# Install system dependencies needed for scapy and ML libs
RUN apt-get update && apt-get install -y \
    gcc \
    libpcap-dev \
    tcpdump \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install pydantic scapy flask-socketio

# Copy application logic
COPY . /app

# Expose API PORT
EXPOSE 5000

# Run using standard Python executable for native threading
CMD ["python", "app.py"]
