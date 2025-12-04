import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io

st.set_page_config(
    page_title="Financial Analysis Suite",
    page_icon="📊",
    layout="wide"
)

# Format options for pandas
pd.options.display.float_format = '{:,.2f}'.format

# ===================== HELPER FUNCTIONS =====================

def get_ticker_data(ticker):
    """Retrieve necessary financial data from yfinance."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # Get beta
        beta = info.get('beta', None)

        # Get market cap (market value of equity)
        market_cap = info.get('marketCap', None)

        # Get total debt
        total_debt = info.get('totalDebt', None)

        # Get interest expense and calculate cost of debt
        interest_expense = info.get('interestExpense', None)

        # Get tax rate
        tax_rate = info.get('effectiveTaxRate', None)

        return {
            'beta': beta,
            'market_cap': market_cap,
            'total_debt': total_debt,
            'interest_expense': interest_expense,
            'tax_rate': tax_rate,
            'company_name': info.get('longName', ticker)
        }
    except Exception as e:
        return {'error': f"Error retrieving data for {ticker}: {str(e)}"}

def calculate_wacc(ticker, risk_free_rate, market_risk_premium=0.08):
    """Calculate WACC for a given ticker."""

    # Get ticker data
    data = get_ticker_data(ticker)

    if 'error' in data:
        return {'error': data['error']}

    # Extract values
    beta = data['beta']
    market_cap = data['market_cap']
    total_debt = data['total_debt']
    interest_expense = data['interest_expense']
    tax_rate = data['tax_rate']

    # Check for missing data and collect warnings
    warnings = []
    if beta is None:
        warnings.append("Beta")
    if market_cap is None:
        warnings.append("Market Cap")
    if total_debt is None:
        warnings.append("Total Debt")
    if interest_expense is None:
        warnings.append("Interest Expense")
    if tax_rate is None:
        warnings.append("Tax Rate")

    # Use defaults for missing values
    beta = beta or 1.0
    market_cap = market_cap or 0
    total_debt = total_debt or 0
    interest_expense = abs(interest_expense) if interest_expense else 0
    tax_rate = tax_rate or 0.21  # Default US corporate tax rate

    # Calculate cost of equity using CAPM
    cost_of_equity = risk_free_rate + (beta * market_risk_premium)

    # Calculate cost of debt
    if total_debt > 0 and interest_expense > 0:
        cost_of_debt = interest_expense / total_debt
    else:
        cost_of_debt = 0.0

    # Calculate total value
    total_value = market_cap + total_debt

    # Calculate weights
    if total_value > 0:
        weight_equity = market_cap / total_value
        weight_debt = total_debt / total_value
    else:
        return {'error': "Total value is zero. Cannot calculate WACC."}

    # Calculate WACC
    wacc = (weight_equity * cost_of_equity) + (weight_debt * cost_of_debt * (1 - tax_rate))

    return {
        'success': True,
        'company_name': data['company_name'],
        'inputs': {
            'risk_free_rate': risk_free_rate,
            'market_risk_premium': market_risk_premium
        },
        'retrieved_data': {
            'beta': beta,
            'market_cap': market_cap,
            'total_debt': total_debt,
            'interest_expense': interest_expense,
            'tax_rate': tax_rate
        },
        'calculated_values': {
            'cost_of_equity': cost_of_equity,
            'cost_of_debt': cost_of_debt,
            'weight_equity': weight_equity,
            'weight_debt': weight_debt
        },
        'wacc': wacc,
        'warnings': warnings
    }

def perform_historical_analysis(ticker_symbol, eff_tax_rate=0.21, scale_factor=1000000):
    """Perform comprehensive historical analysis."""
    try:
        ticker = yf.Ticker(ticker_symbol)

        # Get Income Statement
        income_statement = ticker.financials.T.sort_index()

        # Get Balance Sheet
        balance_sheet = ticker.balance_sheet.T.sort_index()

        # Get Cash Flows
        cash_flows = ticker.cashflow.T.sort_index()

        # Calculate growth rates and margins
        total_revenue = income_statement['Total Revenue']
        gross_profit = income_statement['Gross Profit']
        ebit = income_statement['EBIT']

        gross_margin = gross_profit / total_revenue
        ebit_margin = ebit / total_revenue
        revenue_growth = total_revenue.pct_change()
        ebit_growth = ebit.pct_change()

        # Calculate EBITDA Margin
        ebitda = income_statement['EBIT'] + cash_flows['Depreciation And Amortization']
        ebitda_margin = ebitda / income_statement['Total Revenue']

        # Calculate NWC and Change in NWC
        adj_current_assets = balance_sheet['Current Assets'] - balance_sheet['Cash Cash Equivalents And Short Term Investments']
        adj_current_liabilities = balance_sheet['Current Liabilities'] - balance_sheet['Current Debt And Capital Lease Obligation']
        nwc = adj_current_assets - adj_current_liabilities
        nwc_change = nwc.diff()

        # Calculate Reinvestment
        capital_expenditure = cash_flows['Capital Expenditure'] * -1
        depreciation = cash_flows['Depreciation And Amortization']
        reinvestment = capital_expenditure - depreciation + nwc_change

        # Calculate NOPAT
        nopat = ebit * (1 - eff_tax_rate)

        # Calculate Reinvestment Rate
        reinv_rate = reinvestment / nopat

        # Create summary dataframe
        df_stats = pd.DataFrame({
            'Revenue Growth': revenue_growth,
            'EBIT Growth': ebit_growth,
            'Gross Margin': gross_margin,
            'EBIT Margin': ebit_margin,
            'EBITDA Margin': ebitda_margin,
            'Reinv Rate': reinv_rate
        })

        return {
            'success': True,
            'company_name': ticker.info.get('longName', ticker_symbol),
            'df_stats': df_stats,
            'income_statement': income_statement[['Total Revenue', 'EBIT', 'Gross Profit']] / scale_factor,
            'nopat': nopat / scale_factor,
            'reinvestment': reinvestment / scale_factor,
            'scale_factor': scale_factor
        }
    except Exception as e:
        return {'error': f"Error performing historical analysis: {str(e)}"}

def calculate_dcf_valuation(ticker_symbol, wacc, growth_pattern, ebit_margin_pattern,
                            reinv_rate_pattern, ss_growth, eff_tax_rate=0.21, scale_factor=1000000):
    """Calculate DCF valuation with projections."""
    try:
        ticker = yf.Ticker(ticker_symbol)

        # Get shares outstanding
        shares_outstanding = ticker.info['sharesOutstanding']

        # Get LTM Revenue
        income_statement_quarterly = ticker.quarterly_financials.T
        ltm_revenue = income_statement_quarterly['Total Revenue'].iloc[:4].sum()
        most_recent_date = income_statement_quarterly.index[0]

        # Generate projection dates
        freq_dict = {1:'A-JAN',2:'A-FEB',3:'A-MAR',4:'A-APR', 5:'A-MAY',6:'A-JUN',
                     7:'A-JUL',8:'A-AUG', 9:'A-SEP',10:'A-OCT',11:'A-NOV',12:'A-DEC'}
        f = freq_dict[most_recent_date.month]
        new_dates = pd.date_range(start=most_recent_date, periods=len(growth_pattern)+1, freq=f)

        # Create projections dataframe
        projections_df = pd.DataFrame({
            'Revenue Growth': growth_pattern,
            'Reinvestment Rate': reinv_rate_pattern,
            'EBIT Margin': ebit_margin_pattern
        }, index=new_dates[1:])

        # Project Revenue
        projected_revenue = []
        revenue_t0 = ltm_revenue / scale_factor
        previous_revenue = revenue_t0

        for growth_rate in growth_pattern:
            new_revenue = previous_revenue * (1 + growth_rate)
            projected_revenue.append(new_revenue)
            previous_revenue = new_revenue

        projections_df['Revenue ($M)'] = projected_revenue
        projections_df['EBIT ($M)'] = projections_df['Revenue ($M)'] * projections_df['EBIT Margin']
        projections_df['NOPAT ($M)'] = projections_df['EBIT ($M)'] * (1 - eff_tax_rate)
        projections_df['FCF ($M)'] = projections_df['NOPAT ($M)'] * (1 - projections_df['Reinvestment Rate'])

        # Discount FCFs
        projections_df['Year'] = range(1, len(projections_df) + 1)
        projections_df['PV of FCF ($M)'] = projections_df['FCF ($M)'] / ((1 + wacc/100) ** projections_df['Year'])

        # Calculate Terminal Value
        final_fcf = projections_df['FCF ($M)'].iloc[-1]
        fcf_t_plus_1 = final_fcf * (1 + ss_growth)
        terminal_value = fcf_t_plus_1 / ((wacc / 100) - ss_growth)

        # Discount TV to present
        n = len(projections_df)
        present_value_of_terminal = terminal_value / ((1 + wacc / 100) ** n)

        # Calculate firm value and share price
        pv_fcf_total = projections_df['PV of FCF ($M)'].sum()
        firm_value = pv_fcf_total + present_value_of_terminal
        shares_outstanding_millions = shares_outstanding / scale_factor
        share_price = firm_value / shares_outstanding_millions

        # Get historical stock price
        historical_data = ticker.history(period="1y")

        return {
            'success': True,
            'company_name': ticker.info.get('longName', ticker_symbol),
            'projections_df': projections_df,
            'ltm_revenue': ltm_revenue / scale_factor,
            'terminal_value': terminal_value,
            'present_value_of_terminal': present_value_of_terminal,
            'pv_fcf_total': pv_fcf_total,
            'firm_value': firm_value,
            'share_price': share_price,
            'shares_outstanding': shares_outstanding_millions,
            'historical_data': historical_data
        }
    except Exception as e:
        return {'error': f"Error calculating DCF: {str(e)}"}

# ===================== MAIN APP =====================

st.title("📊 Financial Analysis Suite")
st.markdown("### Comprehensive DCF Valuation and Financial Analysis Tools")

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "💰 WACC Calculator", "📈 Historical Analysis", "🎯 DCF Model"])

# ===================== HOME TAB =====================
with tab1:
    st.header("Welcome to the Financial Analysis Suite")

    st.markdown("""
    This application provides comprehensive financial analysis tools for equity valuation and investment analysis.

    ### Available Tools:

    #### 💰 WACC Calculator
    Calculate the Weighted Average Cost of Capital (WACC) for any publicly traded company using:
    - Real-time market data from Yahoo Finance
    - CAPM model for cost of equity
    - Market-based cost of debt

    #### 📈 Historical Analysis
    Analyze historical financial performance including:
    - Revenue and EBIT growth rates
    - Profit margins (Gross, EBIT, EBITDA)
    - Reinvestment rates and NOPAT
    - 4-year historical trends

    #### 🎯 DCF Model
    Build a complete Discounted Cash Flow valuation model:
    - Project future cash flows
    - Calculate terminal value
    - Determine intrinsic share price
    - Compare to current market price

    ### How to Use:
    1. Navigate to any tab above
    2. Enter a stock ticker symbol (e.g., AAPL, MSFT, GOOGL)
    3. Adjust parameters as needed
    4. View comprehensive analysis and visualizations

    ### Data Source:
    All financial data is sourced from Yahoo Finance via the yfinance library.

    ---

    **Created by Carlo Harneit | Vanderbilt University**
    """)

# ===================== WACC CALCULATOR TAB =====================
with tab2:
    st.header("💰 WACC Calculator")
    st.markdown("### Weighted Average Cost of Capital")

    # Create input form
    with st.form("wacc_form"):
        st.subheader("Input Parameters")

        col1, col2 = st.columns(2)

        with col1:
            wacc_ticker = st.text_input(
                "Ticker Symbol",
                placeholder="e.g., AAPL, MSFT, GOOGL",
                help="Enter the stock ticker symbol to analyze"
            ).strip().upper()

        with col2:
            risk_free_rate = st.number_input(
                "Risk-Free Rate (%)",
                value=4.5,
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                help="Current treasury bond rate (e.g., 10-year T-bill rate)"
            )

        market_risk_premium = st.number_input(
            "Market Risk Premium (%)",
            value=8.0,
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            help="Expected market return minus risk-free rate"
        )

        submit_wacc = st.form_submit_button("Calculate WACC", use_container_width=True)

    # Process the form submission
    if submit_wacc:
        if not wacc_ticker:
            st.error("Please enter a ticker symbol")
        else:
            with st.spinner(f"Retrieving data for {wacc_ticker} and calculating WACC..."):
                result = calculate_wacc(
                    wacc_ticker,
                    risk_free_rate / 100,
                    market_risk_premium / 100
                )

            if 'error' in result:
                st.error(result['error'])
            else:
                # Display company name
                st.success(f"**{result['company_name']}**")

                # Display warnings if any
                if result['warnings']:
                    st.warning(
                        f"⚠️ **Missing Data**: {', '.join(result['warnings'])}. Default values were used."
                    )

                # Display WACC prominently
                st.markdown("---")
                st.metric(
                    label="WACC (Weighted Average Cost of Capital)",
                    value=f"{result['wacc'] * 100:.2f}%",
                    delta=None
                )
                st.markdown("---")

                # Display input parameters
                st.subheader("Input Parameters")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Risk-Free Rate", f"{result['inputs']['risk_free_rate'] * 100:.2f}%")
                with col2:
                    st.metric("Market Risk Premium", f"{result['inputs']['market_risk_premium'] * 100:.2f}%")

                # Display retrieved data
                st.subheader("Retrieved Data")
                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Beta", f"{result['retrieved_data']['beta']:.2f}")
                    st.metric("Market Cap (Equity)", f"${result['retrieved_data']['market_cap']:,.0f}")
                    st.metric("Total Debt", f"${result['retrieved_data']['total_debt']:,.0f}")

                with col2:
                    st.metric("Interest Expense", f"${result['retrieved_data']['interest_expense']:,.0f}")
                    st.metric("Tax Rate", f"{result['retrieved_data']['tax_rate'] * 100:.2f}%")

                # Display calculated values
                st.subheader("Calculated Values")
                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Cost of Equity", f"{result['calculated_values']['cost_of_equity'] * 100:.2f}%")
                    st.metric("Weight of Equity", f"{result['calculated_values']['weight_equity'] * 100:.2f}%")

                with col2:
                    st.metric("Cost of Debt", f"{result['calculated_values']['cost_of_debt'] * 100:.2f}%")
                    st.metric("Weight of Debt", f"{result['calculated_values']['weight_debt'] * 100:.2f}%")

                # Display formula explanation
                with st.expander("📖 WACC Formula"):
                    st.markdown("""
                    **WACC = (E/V × Re) + (D/V × Rd × (1-Tc))**

                    Where:
                    - E = Market value of equity (Market Cap)
                    - D = Market value of debt (Total Debt)
                    - V = E + D (Total firm value)
                    - Re = Cost of equity (calculated using CAPM)
                    - Rd = Cost of debt (Interest Expense / Total Debt)
                    - Tc = Corporate tax rate

                    **Cost of Equity (CAPM):**

                    Re = Rf + β × (Rm - Rf)

                    Where:
                    - Rf = Risk-free rate
                    - β = Beta (systematic risk)
                    - Rm - Rf = Market risk premium
                    """)

# ===================== HISTORICAL ANALYSIS TAB =====================
with tab3:
    st.header("📈 Historical Analysis")
    st.markdown("### Analyze Historical Financial Performance")

    with st.form("historical_form"):
        col1, col2 = st.columns(2)

        with col1:
            hist_ticker = st.text_input(
                "Ticker Symbol",
                value="MSFT",
                placeholder="e.g., AAPL, MSFT, GOOGL"
            ).strip().upper()

        with col2:
            hist_tax_rate = st.number_input(
                "Effective Tax Rate (%)",
                value=21.0,
                min_value=0.0,
                max_value=100.0,
                step=0.1
            )

        submit_hist = st.form_submit_button("Run Historical Analysis", use_container_width=True)

    if submit_hist:
        if not hist_ticker:
            st.error("Please enter a ticker symbol")
        else:
            with st.spinner(f"Analyzing historical data for {hist_ticker}..."):
                result = perform_historical_analysis(hist_ticker, hist_tax_rate / 100)

            if 'error' in result:
                st.error(result['error'])
            else:
                st.success(f"**{result['company_name']}**")

                st.markdown("---")

                # Display key metrics summary
                st.subheader("Key Historical Metrics")
                st.dataframe(result['df_stats'].style.format({
                    'Revenue Growth': '{:.2%}',
                    'EBIT Growth': '{:.2%}',
                    'Gross Margin': '{:.2%}',
                    'EBIT Margin': '{:.2%}',
                    'EBITDA Margin': '{:.2%}',
                    'Reinv Rate': '{:.2%}'
                }), use_container_width=True)

                # Display income statement data
                st.subheader("Income Statement Data ($M)")
                st.dataframe(result['income_statement'], use_container_width=True)

                # Display NOPAT and Reinvestment
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("NOPAT ($M)")
                    st.dataframe(result['nopat'])

                with col2:
                    st.subheader("Reinvestment ($M)")
                    st.dataframe(result['reinvestment'])

                # Explanation
                with st.expander("📖 Understanding the Metrics"):
                    st.markdown("""
                    **Revenue Growth**: Year-over-year percentage change in total revenue

                    **EBIT Growth**: Year-over-year percentage change in earnings before interest and taxes

                    **Gross Margin**: Gross Profit / Revenue - measures profitability before operating expenses

                    **EBIT Margin**: EBIT / Revenue - measures operating profitability

                    **EBITDA Margin**: (EBIT + D&A) / Revenue - measures cash-based operating profitability

                    **Reinvestment Rate**: Reinvestment / NOPAT - measures how much profit is reinvested

                    **NOPAT**: Net Operating Profit After Tax = EBIT × (1 - Tax Rate)

                    **Reinvestment**: CapEx - Depreciation + Change in NWC
                    """)

# ===================== DCF MODEL TAB =====================
with tab4:
    st.header("🎯 DCF Valuation Model")
    st.markdown("### Discounted Cash Flow Analysis")

    with st.form("dcf_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            dcf_ticker = st.text_input(
                "Ticker Symbol",
                value="MSFT",
                placeholder="e.g., AAPL, MSFT, GOOGL"
            ).strip().upper()

        with col2:
            dcf_wacc = st.number_input(
                "WACC (%)",
                value=8.5,
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                help="Use the WACC Calculator tab to determine this"
            )

        with col3:
            dcf_tax_rate = st.number_input(
                "Effective Tax Rate (%)",
                value=19.0,
                min_value=0.0,
                max_value=100.0,
                step=0.1
            )

        st.subheader("Projection Assumptions")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Revenue Growth Rates (by year)**")
            growth_input = st.text_area(
                "Enter comma-separated values",
                value="0.20, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.08, 0.08, 0.06",
                help="Enter growth rates as decimals (e.g., 0.20 for 20%)"
            )

            st.markdown("**EBIT Margin (by year)**")
            ebit_margin_input = st.text_area(
                "Enter comma-separated values",
                value="0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46",
                help="Enter EBIT margins as decimals (e.g., 0.46 for 46%)"
            )

        with col2:
            st.markdown("**Reinvestment Rate (by year)**")
            reinv_input = st.text_area(
                "Enter comma-separated values",
                value="0.4, 0.4, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2",
                help="Enter reinvestment rates as decimals"
            )

            terminal_growth = st.number_input(
                "Terminal Growth Rate (%)",
                value=3.0,
                min_value=0.0,
                max_value=10.0,
                step=0.1,
                help="Long-term perpetual growth rate"
            )

        submit_dcf = st.form_submit_button("Calculate DCF Valuation", use_container_width=True)

    if submit_dcf:
        if not dcf_ticker:
            st.error("Please enter a ticker symbol")
        else:
            try:
                # Parse inputs
                growth_pattern = [float(x.strip()) for x in growth_input.split(',')]
                ebit_margin_pattern = [float(x.strip()) for x in ebit_margin_input.split(',')]
                reinv_rate_pattern = [float(x.strip()) for x in reinv_input.split(',')]

                # Validate lengths match
                if not (len(growth_pattern) == len(ebit_margin_pattern) == len(reinv_rate_pattern)):
                    st.error("All projection patterns must have the same number of years")
                else:
                    with st.spinner(f"Calculating DCF valuation for {dcf_ticker}..."):
                        result = calculate_dcf_valuation(
                            dcf_ticker,
                            dcf_wacc,
                            growth_pattern,
                            ebit_margin_pattern,
                            reinv_rate_pattern,
                            terminal_growth / 100,
                            dcf_tax_rate / 100
                        )

                    if 'error' in result:
                        st.error(result['error'])
                    else:
                        st.success(f"**{result['company_name']}**")

                        st.markdown("---")

                        # Display key valuation metrics
                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            st.metric("Intrinsic Share Price", f"${result['share_price']:.2f}")

                        with col2:
                            current_price = result['historical_data']['Close'].iloc[-1]
                            st.metric("Current Market Price", f"${current_price:.2f}")

                        with col3:
                            upside = ((result['share_price'] - current_price) / current_price) * 100
                            st.metric("Upside/(Downside)", f"{upside:.1f}%")

                        with col4:
                            st.metric("Firm Value ($M)", f"${result['firm_value']:,.0f}")

                        st.markdown("---")

                        # Display projections
                        st.subheader("Cash Flow Projections")
                        st.dataframe(result['projections_df'].style.format({
                            'Revenue Growth': '{:.2%}',
                            'Reinvestment Rate': '{:.2%}',
                            'EBIT Margin': '{:.2%}',
                            'Revenue ($M)': '{:,.2f}',
                            'EBIT ($M)': '{:,.2f}',
                            'NOPAT ($M)': '{:,.2f}',
                            'FCF ($M)': '{:,.2f}',
                            'Year': '{:.0f}',
                            'PV of FCF ($M)': '{:,.2f}'
                        }), use_container_width=True)

                        # Display valuation breakdown
                        st.subheader("Valuation Breakdown")
                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric("PV of Projected FCFs ($M)", f"${result['pv_fcf_total']:,.2f}")
                            st.metric("Terminal Value ($M)", f"${result['terminal_value']:,.2f}")

                        with col2:
                            st.metric("PV of Terminal Value ($M)", f"${result['present_value_of_terminal']:,.2f}")
                            st.metric("Shares Outstanding (M)", f"{result['shares_outstanding']:,.2f}")

                        # Plot historical price vs valuation
                        st.subheader("Historical Price vs DCF Valuation")

                        fig, ax = plt.subplots(figsize=(12, 6))

                        # Plot historical price
                        ax.plot(result['historical_data'].index, result['historical_data']['Close'],
                               label='Historical Close Price', color='blue', linewidth=2)

                        # Plot DCF valuation line
                        ax.axhline(y=result['share_price'], color='green', linestyle='-',
                                  linewidth=2, label=f'DCF Estimate: ${result["share_price"]:.2f}')

                        # Formatting
                        ax.set_title(f"{dcf_ticker} - 1 Year Stock Price vs. DCF Valuation", fontsize=14, fontweight='bold')
                        ax.set_xlabel("Date", fontsize=12)
                        ax.set_ylabel("Stock Price ($)", fontsize=12)
                        ax.legend(loc='best', fontsize=10)
                        ax.grid(True, alpha=0.3)

                        plt.tight_layout()
                        st.pyplot(fig)

                        # Explanation
                        with st.expander("📖 DCF Model Explanation"):
                            st.markdown("""
                            **Discounted Cash Flow (DCF) Model**

                            The DCF model values a company based on its projected future cash flows:

                            1. **Project Revenue**: Use growth rates to project future revenue
                            2. **Calculate EBIT**: Revenue × EBIT Margin
                            3. **Calculate NOPAT**: EBIT × (1 - Tax Rate)
                            4. **Calculate FCF**: NOPAT × (1 - Reinvestment Rate)
                            5. **Discount to Present**: FCF / (1 + WACC)^year
                            6. **Terminal Value**: FCF(final) × (1 + g) / (WACC - g)
                            7. **Firm Value**: Sum of PV(FCFs) + PV(Terminal Value)
                            8. **Share Price**: Firm Value / Shares Outstanding

                            **Key Assumptions:**
                            - WACC: Discount rate reflecting the cost of capital
                            - Growth Rates: Expected revenue growth over projection period
                            - Terminal Growth: Perpetual growth rate beyond projection period
                            - Margins & Reinvestment: Operating efficiency and capital needs
                            """)

            except ValueError as e:
                st.error(f"Invalid input format: {str(e)}. Please ensure all values are numbers separated by commas.")

# Add footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 0.9em;'>
    Financial Analysis Suite | Data sourced from Yahoo Finance via yfinance | Carlo Harneit - Vanderbilt University
    </div>
    """,
    unsafe_allow_html=True
)
