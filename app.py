import os
import io
import json
import uuid
import subprocess
import traceback
from statistics import median


from pathlib import Path

import boto3
import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify,
    send_file
)

from werkzeug.utils import secure_filename

import sqlite3
import threading
import zipfile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor


app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "cloud-analytics-local-secret"
)

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

BUCKET_NAME = "cpds-2026-2005-176442024878-eu-north-1-an"
AWS_REGION = "eu-north-1"

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

SPARK_SUBMIT = "/home/ubuntu/spark-3.5.7-bin-hadoop3/bin/spark-submit"

PYSPARK_PYTHON = str(BASE_DIR / "venv" / "bin" / "python")

PROCESSING_SCRIPT = BASE_DIR / "spark_jobs" / "process_dataset.py"

ALLOWED_EXTENSIONS = {"csv", "parquet", "json"}

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION
)


# Persistent job history stored on the EC2 instance.
DATABASE_PATH = BASE_DIR / "outputs" / "jobs.db"
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

# Run Spark processing outside the upload request.
job_executor = ThreadPoolExecutor(max_workers=2)


def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_jobs_db():
    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                start_time TEXT,
                end_time TEXT,
                output_path TEXT,
                error_message TEXT
            )
        """)
        connection.commit()

    # A process restart stops in-process background tasks. Mark unfinished
    # records as failed instead of leaving them permanently queued/running.
    with get_db_connection() as connection:
        connection.execute("""
            UPDATE jobs
            SET status = 'failed',
                end_time = ?,
                error_message = 'The application restarted before this job completed.'
            WHERE status IN ('queued', 'running')
        """, (datetime.now(timezone.utc).isoformat(),))
        connection.commit()


def update_job(job_id, **fields):
    allowed_fields = {
        "status", "start_time", "end_time", "output_path", "error_message"
    }
    updates = {key: value for key, value in fields.items() if key in allowed_fields}
    if not updates:
        return

    assignments = ", ".join(f"{field} = ?" for field in updates)
    values = list(updates.values()) + [job_id]

    with get_db_connection() as connection:
        connection.execute(
            f"UPDATE jobs SET {assignments} WHERE job_id = ?",
            values
        )
        connection.commit()


def get_job_history():
    with get_db_connection() as connection:
        rows = connection.execute("""
            SELECT job_id, filename, status, created_at, start_time,
                   end_time, output_path, error_message
            FROM jobs
            ORDER BY created_at DESC
            LIMIT 50
        """).fetchall()
    return [dict(row) for row in rows]


initialize_jobs_db()


def allowed_file(filename):

    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def load_processing_summary(output_path):

    # Build summary folder path
    output_key = output_path.replace(
        f"s3a://{BUCKET_NAME}/",
        "",
        1
    )

    summary_prefix = (
        output_key.rstrip("/") + "_summary/"
    )

    # Find summary text file
    response = s3.list_objects_v2(
        Bucket=BUCKET_NAME,
        Prefix=summary_prefix
    )

    summary_files = [
        obj["Key"]
        for obj in response.get("Contents", [])
        if obj["Key"].endswith(".txt")
    ]

    if not summary_files:
        raise FileNotFoundError(
            "Spark summary file was not found in S3."
        )

    # Read summary JSON
    summary_object = s3.get_object(
        Bucket=BUCKET_NAME,
        Key=summary_files[0]
    )

    summary_text = summary_object["Body"].read().decode("utf-8")

    return json.loads(summary_text)


def build_dashboard_data(processing_result=None):

    # Empty dashboard before a dataset is uploaded
    if not processing_result:

        return {
            "total_rows": 0,
            "total_columns": 0,
            "missing_values": 0,
            "category_data": [],
            "aggregation_data": [],
            "top_values": [],
            "category_chart_title": "Category Distribution",
            "category_chart_description": "Upload a dataset to display category frequencies",
            "aggregation_chart_title": "Grouped Analysis",
            "aggregation_chart_description": "Upload a dataset to display grouped results"
        }

    analytics = processing_result.get(
        "dynamic_analytics", {}
    )

    column_statistics = processing_result.get(
        "column_statistics", []
    )

    missing_values = sum(
        int(column.get("null_count", 0) or 0)
        for column in column_statistics
    )

    # Use the first available categorical distribution
    distributions = analytics.get(
        "category_distributions", []
    )

    first_distribution = (
        distributions[0] if distributions else {}
    )

    category_values = first_distribution.get(
        "values", []
    )

    category_data = [
        {
            "label": str(item.get("value") if item.get("value") is not None else "NULL"),
            "count": int(item.get("count", 0) or 0)
        }
        for item in category_values
    ]

    category_column = first_distribution.get(
        "column", "Category"
    )

    # Use the first available grouped aggregation
    aggregations = analytics.get(
        "grouped_aggregations", []
    )

    first_aggregation = (
        aggregations[0] if aggregations else {}
    )

    aggregation_groups = first_aggregation.get(
        "groups", []
    )

    aggregation_data = [
        {
            "label": str(group.get("category") if group.get("category") is not None else "NULL"),
            "total": float(group.get("total") or 0),
            "average": (
                float(group["average"])
                if group.get("average") is not None
                else None
            ),
            "records": int(group.get("records", 0) or 0)
        }
        for group in aggregation_groups
    ]

    category_chart_title = (
        f"Distribution of {category_column}"
        if category_data
        else "Category Distribution"
    )

    category_chart_description = (
        f"Frequency of values in {category_column}"
        if category_data
        else "No categorical distribution is available for this dataset"
    )

    if first_aggregation:
        aggregation_chart_title = (
            f"{first_aggregation.get('numeric_column', 'Numeric Value')} "
            f"by {first_aggregation.get('category_column', 'Category')}"
        )
        aggregation_chart_description = (
            "Grouped totals calculated by Apache Spark"
        )
    else:
        aggregation_chart_title = "Grouped Analysis"
        aggregation_chart_description = (
            "No suitable categorical and numeric columns were found"
        )

    # Build the table from grouped results; fall back to category counts.
    top_values = aggregation_data[:10]

    if not top_values:
        top_values = [
            {
                "label": item["label"],
                "records": item["count"],
                "total": None,
                "average": None
            }
            for item in category_data[:10]
        ]

    return {
        "total_rows": int(
            processing_result.get("clean_rows", 0) or 0
        ),
        "total_columns": int(
            processing_result.get("total_columns", 0) or 0
        ),
        "missing_values": missing_values,
        "category_data": category_data,
        "aggregation_data": aggregation_data,
        "top_values": top_values,
        "category_chart_title": category_chart_title,
        "category_chart_description": category_chart_description,
        "aggregation_chart_title": aggregation_chart_title,
        "aggregation_chart_description": aggregation_chart_description
    }


def render_dashboard(
    error=None,
    upload_error=None,
    processing_result=None,
    benchmark_result=None
):

    dashboard_data = build_dashboard_data(
        processing_result
    )

    return render_template(
        "index.html",
        **dashboard_data,
        error=error,
        upload_error=upload_error,
        processing_result=processing_result,
        benchmark_result=benchmark_result,
        jobs=get_job_history()
    )


@app.route("/")
def index():

    job_id = request.args.get("job_id", "").strip()
    processing_result = None

    if job_id:
        with get_db_connection() as connection:
            job = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,)
            ).fetchone()

        if job and job["status"] == "completed":
            try:
                summary = load_processing_summary(job["output_path"])
                summary["filename"] = job["filename"]
                summary["job_id"] = job_id
                processing_result = build_processing_result(
                    summary,
                    job["output_path"]
                )
            except Exception:
                traceback.print_exc()

    return render_dashboard(processing_result=processing_result)


def build_processing_result(summary, output_path):

    return {
        "filename": summary.get("filename", "Uploaded dataset"),
        "job_id": summary.get("job_id", ""),
        "original_rows": summary.get("original_rows", 0),
        "total_columns": summary.get("total_columns", 0),
        "column_names": summary.get("column_names", []),
        "column_statistics": summary.get("column_statistics", []),
        "descriptive_statistics": summary.get("descriptive_statistics", []),
        "dynamic_analytics": summary.get("dynamic_analytics", {}),
        "ml_analytics": summary.get("ml_analytics", {}),
        "preview": summary.get("preview", []),
        "clean_rows": summary.get("clean_rows", 0),
        "removed_rows": summary.get("removed_rows", 0),
        "removal_percentage": summary.get("removal_percentage", 0),
        "preparation_operations": summary.get("preparation_operations", []),
        "output_path": output_path
    }


@app.route("/benchmark", methods=["POST"])
def run_performance_benchmark():

    output_path = request.form.get("output_path", "").strip()

    if not output_path.startswith(f"s3a://{BUCKET_NAME}/"):
        return render_dashboard(
            upload_error="The dataset output path is invalid. Please upload the dataset again."
        )

    benchmark_id = str(uuid.uuid4())
    benchmark_file = UPLOAD_FOLDER / f"{benchmark_id}_benchmark.json"
    benchmark_results = []

    try:
        summary = load_processing_summary(output_path)
        processing_result = build_processing_result(summary, output_path)

        # Compare the closest configurations supported by the current 2-vCPU EC2 instance.
        configurations = [
            (1, "local[1]"),
            (2, "local[2]")
        ]

        for worker_threads, master in configurations:
            command = [
                SPARK_SUBMIT,
                "--master", master,
                "--conf", "spark.ui.enabled=false",
                str(BASE_DIR / "spark_jobs" / "benchmark_spark.py"),
                output_path,
                str(benchmark_file),
                "3"
            ]

            spark_env = os.environ.copy()
            spark_env["PYSPARK_PYTHON"] = PYSPARK_PYTHON
            spark_env["PYSPARK_DRIVER_PYTHON"] = PYSPARK_PYTHON

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=3600,
                env=spark_env
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"Benchmark failed for {master}: "
                    + (result.stderr[-2500:] or result.stdout[-2500:])
                )

            with open(benchmark_file, "r", encoding="utf-8") as benchmark_input:
                run_result = json.load(benchmark_input)

            benchmark_results.append({
                "worker_threads": worker_threads,
                "master": master,
                "tasks": run_result["tasks"]
            })

        # Calculate average and median execution times.
        # Median is used as the primary comparison metric because it is less
        # affected by first-run initialization overhead and timing outliers.
        # local[1] remains the baseline for speedup and efficiency.
        task_names = list(benchmark_results[0]["tasks"].keys())
        task_summaries = []

        for task_name in task_names:
            baseline_times = benchmark_results[0]["tasks"][task_name]["times_seconds"]
            baseline_median = median(baseline_times)
            configurations_summary = []

            for config in benchmark_results:
                times = config["tasks"][task_name]["times_seconds"]
                average_time = sum(times) / len(times)
                median_time = median(times)
                speedup = baseline_median / median_time if median_time else 0
                efficiency = (speedup / config["worker_threads"]) * 100

                configurations_summary.append({
                    "worker_threads": config["worker_threads"],
                    "master": config["master"],
                    "times_seconds": times,
                    "average_seconds": round(average_time, 4),
                    "median_seconds": round(median_time, 4),
                    "speedup": round(speedup, 4),
                    "efficiency_percent": round(efficiency, 2)
                })

            task_summaries.append({
                "name": task_name,
                "label": benchmark_results[0]["tasks"][task_name]["label"],
                "columns": benchmark_results[0]["tasks"][task_name].get("columns", []),
                "features": benchmark_results[0]["tasks"][task_name].get("features", []),
                "configurations": configurations_summary
            })

        benchmark_result = {
            "benchmark_id": benchmark_id,
            "dataset_path": output_path,
            "worker_note": "local[1] and local[2] are Spark local execution-thread configurations on this 2-vCPU EC2 instance; they are not separate worker nodes.",
            "runs_per_configuration": 3,
            "comparison_metric": "median",
            "metric_note": "Median execution time is used for speedup and efficiency; average time is also reported.",
            "tasks": task_summaries
        }

        benchmark_key = f"results/benchmarks/{benchmark_id}/benchmark.json"
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=benchmark_key,
            Body=json.dumps(benchmark_result, indent=2).encode("utf-8"),
            ContentType="application/json"
        )
        benchmark_result["s3_path"] = f"s3://{BUCKET_NAME}/{benchmark_key}"

        return render_dashboard(
            processing_result=processing_result,
            benchmark_result=benchmark_result
        )

    except subprocess.TimeoutExpired:
        return render_dashboard(
            upload_error="Performance benchmarking timed out. Please try again later."
        )

    except Exception as e:
        traceback.print_exc()
        return render_dashboard(
            upload_error=f"Performance benchmarking failed: {e}"
        )

    finally:
        if benchmark_file.exists():
            benchmark_file.unlink()


def process_dataset_background(job_id, filename, local_path, input_key, output_path, processing_options):

    try:
        update_job(
            job_id,
            status="running",
            start_time=datetime.now(timezone.utc).isoformat()
        )

        # Upload the original dataset to S3.
        s3.upload_file(str(local_path), BUCKET_NAME, input_key)
        input_path = f"s3a://{BUCKET_NAME}/{input_key}"

        # Run the existing Spark processing script without changing its logic.
        command = [
            SPARK_SUBMIT,
            str(PROCESSING_SCRIPT),
            input_path,
            output_path,
            json.dumps(processing_options)
        ]

        spark_env = os.environ.copy()
        spark_env["PYSPARK_PYTHON"] = PYSPARK_PYTHON
        spark_env["PYSPARK_DRIVER_PYTHON"] = PYSPARK_PYTHON

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=1800,
            env=spark_env
        )

        print(result.stdout)
        print(result.stderr)

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr[-3000:] or result.stdout[-3000:] or
                "Spark processing failed."
            )

        # Confirm the summary exists before marking the job completed.
        load_processing_summary(output_path)

        update_job(
            job_id,
            status="completed",
            end_time=datetime.now(timezone.utc).isoformat()
        )

    except Exception as error:
        traceback.print_exc()
        update_job(
            job_id,
            status="failed",
            end_time=datetime.now(timezone.utc).isoformat(),
            error_message=str(error)[-3000:]
        )

    finally:
        if local_path.exists():
            local_path.unlink()


@app.route("/upload", methods=["POST"])
def upload_dataset():

    if "dataset" not in request.files:
        return render_dashboard(upload_error="Please select a dataset file.")

    file = request.files["dataset"]

    if file.filename == "":
        return render_dashboard(upload_error="No file selected.")

    if not allowed_file(file.filename):
        return render_dashboard(
            upload_error="Only CSV, JSON and Parquet files are supported."
        )

    job_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    local_path = UPLOAD_FOLDER / f"{job_id}_{filename}"
    input_key = f"datasets/uploads/{job_id}/{filename}"
    output_path = (
        f"s3a://{BUCKET_NAME}/datasets/processed/uploads/{job_id}/"
    )

    option_names = {
        "normalize_blanks", "remove_empty_rows", "remove_duplicates",
        "category_distribution", "grouped_aggregation", "numeric_correlation",
        "kmeans", "classification"
    }
    processing_options = {
        name: (name in request.form.getlist("operations"))
        for name in option_names
    }

    try:
        file.save(str(local_path))

        with get_db_connection() as connection:
            connection.execute("""
                INSERT INTO jobs (
                    job_id, filename, status, created_at, output_path
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                job_id,
                filename,
                "queued",
                datetime.now(timezone.utc).isoformat(),
                output_path
            ))
            connection.commit()

        job_executor.submit(
            process_dataset_background,
            job_id,
            filename,
            local_path,
            input_key,
            output_path,
            processing_options
        )

        return redirect(url_for("index", job_id=job_id))

    except Exception as error:
        traceback.print_exc()
        if local_path.exists():
            local_path.unlink()
        return render_dashboard(
            upload_error=f"Could not start processing: {error}"
        )


@app.route("/api/jobs")
def api_jobs():
    return jsonify({"jobs": get_job_history()})


@app.route("/api/jobs/<job_id>")
def api_job_status(job_id):
    with get_db_connection() as connection:
        job = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (job_id,)
        ).fetchone()

    if not job:
        return jsonify({"error": "Job not found"}), 404

    return jsonify(dict(job))


@app.route("/download/<job_id>")
def download_job_results(job_id):

    with get_db_connection() as connection:
        job = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (job_id,)
        ).fetchone()

    if not job:
        return "Job not found.", 404

    if job["status"] != "completed":
        return "Results are not ready yet.", 400

    output_path = job["output_path"] or ""
    expected_prefix = f"s3a://{BUCKET_NAME}/datasets/processed/uploads/"

    # Only allow downloads from this application's processed-dataset prefix.
    if not output_path.startswith(expected_prefix):
        return "Invalid output location.", 400

    output_key = output_path.replace(f"s3a://{BUCKET_NAME}/", "", 1)
    zip_buffer = io.BytesIO()

    try:
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            paginator = s3.get_paginator("list_objects_v2")
            prefixes = [
                output_key.rstrip("/") + "/",
                output_key.rstrip("/") + "_summary/"
            ]

            for prefix in prefixes:
                for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
                    for obj in page.get("Contents", []):
                        key = obj["Key"]
                        if key.endswith("/"):
                            continue

                        response = s3.get_object(Bucket=BUCKET_NAME, Key=key)
                        body = response["Body"].read()

                        if key.startswith(output_key.rstrip("/") + "_summary/"):
                            archive_name = "summary/" + key.rsplit("/", 1)[-1]
                        else:
                            archive_name = "parquet/" + key[len(output_key.rstrip("/")) + 1:]

                        archive.writestr(archive_name, body)

        if not zip_buffer.getbuffer().nbytes:
            return "No result files were found.", 404

        zip_buffer.seek(0)
        return send_file(
            zip_buffer,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"analytics_results_{job_id[:8]}.zip"
        )

    except Exception:
        traceback.print_exc()
        return "Could not download the results from S3.", 500


@app.errorhandler(413)
def file_too_large(error):

    return render_dashboard(
        upload_error="File is too large. Maximum size is 100 MB."
    ), 413


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
