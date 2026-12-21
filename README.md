
# Cloud-Based Parallel Data Processing Service

A cloud-based platform for processing, preparing, analyzing, and visualizing large datasets using Apache Spark and AWS cloud infrastructure.

## Project Overview

The Cloud-Based Parallel Data Processing Service provides a web-based environment where users can upload datasets and perform distributed data processing and analytics.

The platform integrates Apache Spark for data processing, Flask for the web application, and Amazon S3 for cloud storage.

## Live Application

**Application URL:** http://16.171.148.194

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Flask | Web application framework |
| Apache Spark | Parallel data processing |
| Spark MLlib | Machine Learning |
| AWS EC2 | Cloud computing infrastructure |
| Amazon S3 | Cloud object storage |
| Pandas & NumPy | Data handling and numerical operations |
| SQLite | Job history management |
| Gunicorn | Python application server |
| Nginx | Web server and reverse proxy |
| HTML & CSS | User interface |

## Main Features

### 1. Dataset Upload
- Upload CSV, JSON, and Parquet files.
- Validate uploaded datasets.
- Store datasets in Amazon S3.
- Inspect dataset information.

### 2. Data Preparation
- Convert blank text values to NULL.
- Remove completely empty rows.
- Remove duplicate rows.

### 3. Data Analytics
- Category Distribution.
- Grouped Aggregation.
- Numeric Correlation Analysis.
- Dataset statistics and summaries.

### 4. Machine Learning
- K-Means Clustering using Spark MLlib.
- Logistic Regression Classification using Spark MLlib.

### 5. Job Management
- Submit data processing jobs.
- Monitor job execution status.
- View job history.
- Inspect processing results and errors.
- Download processing outputs.

### 6. Performance Benchmarking
- Compare Spark execution configurations.
- Measure execution time.
- Calculate speedup and efficiency.
- Visualize benchmark results.

## System Architecture

The application follows a cloud-based processing architecture:

1. Users access the web application through a browser.
2. Flask handles uploads and processing requests.
3. Uploaded datasets are stored in Amazon S3.
4. Apache Spark processes datasets and executes analytics.
5. Spark MLlib performs machine learning tasks.
6. Processing results are stored in cloud storage.
7. The application displays results and provides downloads.

## Project Structure

```text
cloud-data-analytics/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── spark_jobs/
│   ├── process_dataset.py
│   └── benchmark_spark.py
│
├── templates/
│   └── index.html
│
├── static/
│   └── css/
│       ├── dashboard.css
│       └── job-history.css
│
├── uploads/
│   └── .gitkeep
│
└── outputs/
    └── .gitkeep
```

## Cloud Deployment

The application is deployed on an AWS EC2 instance.

- **Web Server:** Nginx
- **Application Server:** Gunicorn
- **Processing Engine:** Apache Spark
- **Cloud Storage:** Amazon S3
- **Operating System:** Ubuntu

## Installation and Setup

### Prerequisites

- Python 3
- Java 17
- Apache Spark 3.5.7
- AWS account and configured IAM permissions
- Git

### Clone the Repository

```bash
git clone https://github.com/yazannazzal321/cloud-based-data-processing-service.git

cd cloud-based-data-processing-service
```

### Create a Virtual Environment

```bash
python3 -m venv venv

source venv/bin/activate
```

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Configure AWS

Configure AWS credentials or an IAM role with the required Amazon S3 permissions.

Set the application-specific environment variables according to the configuration in `app.py`.

### Run the Application

```bash
python app.py
```

## Team Members

- Yazan Adli Nazzal
- Ahmad Monther Shoblaq
- Mohamed Essam Abushahla

## Academic Project

**Course:** Cloud and Distributed Systems (SICT 4313)

**Institution:** Islamic University of Gaza

---

*Cloud-Based Parallel Data Processing Service*
