# Zomato (Eternal) Stock Price Prediction with ESP32

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange)
![Hardware](https://img.shields.io/badge/Hardware-ESP32-red)

A Python-based college project that downloads historical NSE stock data, trains an LSTM model, predicts the next seven trading-day high and low prices, and sends the results to an ESP32 over a USB serial connection.

> **Disclaimer:** This project is for educational purposes only. Its predictions are not financial advice and should not be used to make investment decisions.

## Features

- Downloads historical data for `ETERNAL.NS` with `yfinance`
- Uses a 60-day sliding window for time-series prediction
- Trains a TensorFlow/Keras LSTM model
- Predicts high and low prices for the next seven calendar days
- Saves predictions as CSV files
- Transmits each prediction line to an ESP32 through a serial port

## Project Structure

| File | Description |
| --- | --- |
| `LZomato_updated.py` | Downloads stock data, trains the LSTM model, and generates prediction CSV files |
| `send_to_esp32.py` | Reads `next7days_high_low.csv` and sends predictions to the ESP32 |
| `next7days_high_low.csv` | Example/generated output containing predicted dates, highs, and lows |
| `next7days_range.csv` | Example/generated close-price values |
| `code_usage_guid.txt` | Short usage notes |
| `code_usage_guide.pdf` | PDF version of the usage guide |

## How It Works

1. Historical `High`, `Low`, and `Close` values are downloaded from Yahoo Finance.
2. The values are normalized with `MinMaxScaler` to the range `[0, 1]`.
3. Groups of 60 previous trading days are used as model input.
4. An LSTM predicts the next day's high and low values.
5. The predicted values are converted back to the original price scale.
6. This prediction process is repeated seven times to create a forecast sequence.
7. The high and low forecast is saved to `next7days_high_low.csv`.

### Model Architecture

| Layer | Configuration |
| --- | --- |
| LSTM | 100 units, return sequences |
| Dropout | 20% |
| LSTM | 100 units |
| Dropout | 20% |
| Dense | 50 units |
| Dense | 2 units; high and low output |

The model is trained for 20 epochs with a batch size of 32 and mean squared error loss.

## Requirements

- Python 3.11 or earlier
- Internet access for Yahoo Finance data
- TensorFlow, NumPy, pandas, scikit-learn, yfinance, and pyserial
- An ESP32 for hardware transmission
- A USB data cable and a working serial driver

Python 3.12 and newer may not provide compatible TensorFlow or dependency versions in every environment. Using a virtual environment with Python 3.11 is recommended.

## Installation

Clone the repository:

```bash
git clone https://github.com/Nile5h/Zomato-Stock-Price-Predication-IOT-based-College-Project-.git
cd Zomato-Stock-Price-Predication-IOT-based-College-Project-
```

Create and activate a virtual environment.

### Windows

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install numpy pandas yfinance scikit-learn tensorflow pyserial
```

### Linux/macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas yfinance scikit-learn tensorflow pyserial
```

## Usage

### 1. Generate Predictions

Run:

```bash
python LZomato_updated.py
```

The script downloads data from `2021-01-01` through the end date configured in the script, trains the model, and creates:

- `next7days_high_low.csv`
- `next7days_range.csv`

Example high/low output:

```csv
Date,Predicted_High,Predicted_Low
2025-11-08,317.830197,308.785625
2025-11-09,314.931612,305.887618
```

The CSV dates are based on the last downloaded trading date. Predicted values will change as the source data, model training, and runtime environment change.

### 2. Send Results to the ESP32

On Windows, confirm the ESP32's COM port in Device Manager and update this line in `send_to_esp32.py` if necessary:

```python
ser = serial.Serial("COM7", 115200)
```

For Linux or macOS, use the appropriate device path, for example:

```python
ser = serial.Serial("/dev/ttyUSB0", 115200)
```

Then run:

```bash
python send_to_esp32.py
```

The ESP32 receives one newline-terminated line every four seconds:

```text
YYYY-MM-DD,Low-High
```

For example:

```text
2025-11-08,308.8-317.8
```

The ESP32 firmware must open a serial connection at `115200` baud, read each newline-terminated line, and display it on the connected screen or output device.

## Configuration

To change the stock ticker or training period, update `LZomato_updated.py`:

```python
ticker = "ETERNAL.NS"

df = yf.download(
    ticker,
    start="2021-01-01",
    end="2025-11-09",
    progress=False
)
```

Use an appropriate NSE ticker symbol. The `end` date is an exclusive cutoff in `yfinance`; set it to a date later than the required final training day.

To change the forecast length, update `range(7)`, the `periods=7` values, and the ESP32 loop together.

## Important Limitations

- Stock markets are non-stationary and affected by factors not present in this model.
- The model uses only high, low, and close prices.
- Predictions are generated iteratively, so errors can accumulate across seven days.
- The script does not add realistic trading-day filtering to future dates.
- `next7days_range.csv` does not contain model-generated close predictions; it currently uses `numpy.random.uniform(...)` to generate sample values.
- No automated train/evaluation split or accuracy metrics are currently implemented.
- The ESP32 port is hardcoded, and the serial script does not currently handle connection failures robustly.

## Troubleshooting

### `Data is empty`

Check your internet connection, ticker symbol, date range, and whether Yahoo Finance is reachable.

### TensorFlow installation fails

Confirm that you are using Python 3.11 and a 64-bit environment. Recreate the virtual environment before reinstalling TensorFlow.

### ESP32 port is not found

- Confirm the USB cable supports data.
- Install the ESP32 USB-to-UART driver if required.
- Check the COM port or device path.
- Close other programs using the serial port.

### ESP32 receives no complete lines

Verify that both devices use `115200` baud and that the CSV file exists in the repository directory.
