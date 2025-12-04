# Financial Analysis Suite

A comprehensive financial analysis web application built with Streamlit for equity valuation and investment analysis.

## Features

### 💰 WACC Calculator
Calculate the Weighted Average Cost of Capital (WACC) for any publicly traded company using:
- Real-time market data from Yahoo Finance
- Capital Asset Pricing Model (CAPM) for cost of equity
- Market-based cost of debt calculation

### 📈 Historical Analysis
Analyze historical financial performance including:
- Revenue and EBIT growth rates
- Profit margins (Gross, EBIT, EBITDA)
- Reinvestment rates and NOPAT
- 4-year historical trends with visualizations

### 🎯 DCF Valuation Model
Build a complete Discounted Cash Flow valuation model:
- Project future cash flows with custom growth assumptions
- Calculate terminal value
- Determine intrinsic share price
- Compare to current market price with upside/downside analysis

## Installation

1. Clone this repository:
```bash
git clone https://github.com/YOUR_USERNAME/financial-analysis-suite.git
cd financial-analysis-suite
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run streamlit_app.py
```

## Usage

1. Navigate to any of the four tabs (Home, WACC Calculator, Historical Analysis, or DCF Model)
2. Enter a stock ticker symbol (e.g., AAPL, MSFT, GOOGL)
3. Adjust parameters as needed
4. View comprehensive analysis and visualizations

## Requirements

- Python 3.7+
- yfinance >= 0.2.0
- streamlit >= 1.30.0
- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0

## Data Source

All financial data is sourced from Yahoo Finance via the yfinance library.

## Author

Carlo Harneit - Vanderbilt University

## License

This project is open source and available for educational purposes.
