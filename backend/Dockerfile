FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY backend/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application code
COPY backend/ .

# Create directories for models
RUN mkdir -p /app/models/cp_vton
RUN mkdir -p /app/models/human_parser
RUN mkdir -p /app/temp
RUN mkdir -p /app/logs

# Set permissions
RUN chmod +x /app

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "index:app", "--host", "0.0.0.0", "--port", "8000"]