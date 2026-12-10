
from datetime import datetime, timezone
from pathlib import Path
import uuid
import pandas as pd

from data_processing import ParsingData, DataProcessing
from prediction import model_load, predict


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "stream_sessions.csv"
MODEL_PATH = BASE_DIR / "model" / "final_xgb_model.json"
CONFIG_PATH = BASE_DIR / "model" / "model_config.json"
OUTPUT_DIR = BASE_DIR / "output"


# Streaming Pipeline
def run_pipeline():

    # Load trained model
    loaded_model, best_params, feature_columns = model_load(
        MODEL_PATH,
        CONFIG_PATH
    )

    # Prepare output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate unique filename for each pipeline run
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    output_path = OUTPUT_DIR / f"predicted_results_{run_id}.csv"

    total_records = 0

    # Read stream data in batches
    for batch_number, chunk in enumerate(
        pd.read_csv(DATA_PATH, chunksize=100),
        start=1
    ):
        try:
            # Data processing
            df = ParsingData(chunk)
            df = DataProcessing(df)

            # Prediction
            df_predicted = predict(
                df,
                loaded_model,
                feature_columns,
                threshold=0.5
            )

            # Save predictions
            df_predicted.to_csv(
                output_path,
                mode="a",
                header=not output_path.exists(),
                index=False
            )

            total_records += len(df_predicted)

            print(
                f"Batch {batch_number}: "
                f"{len(df_predicted)} records processed"
            )

        except Exception as e:
            print(f"Batch {batch_number} failed: {e}")
            continue

    print("\nPipeline completed!")
    print(f"Total records processed: {total_records}")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    run_pipeline()
