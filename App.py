import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

st.set_page_config(page_title="Portfolio Simulation", layout="wide", initial_sidebar_state="expanded")

st.title("🔬 Multivariate Stochastic Portfolio Simulation")
st.markdown("Monte Carlo analysis of multi-asset portfolios with correlated returns")

with st.sidebar:
    st.header("⚙️ Configuration")
    
    num_assets = st.slider("Number of Assets", min_value=2, max_value=20, value=5, step=1)
    num_steps = st.slider("Time Steps (Trading Days)", min_value=50, max_value=1000, value=252, step=50)
    num_mc = st.slider("Monte Carlo Paths", min_value=100, max_value=10000, value=1000, step=100)
    initial_value = st.number_input("Initial Value ($)", min_value=1000, max_value=10000000, value=100000, step=10000)
    
    run_button = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

def generate_covariance_matrix(d):
    A = np.random.randn(d, d) * 0.3
    Sigma = (A.T @ A) / d + np.eye(d) * 0.04
    return Sigma

def run_simulation(num_assets, num_steps, num_mc, initial_value):
    d = num_assets
    T = num_steps
    N = num_mc
    V0 = initial_value
    
    mu = (0.05 + np.random.rand(d) * 0.10) / 252
    Sigma = generate_covariance_matrix(d)
    
    raw_weights = np.random.rand(d)
    w = raw_weights / raw_weights.sum()
    
    L = np.linalg.cholesky(Sigma)
    
    paths = np.zeros((N, T + 1))
    paths[:, 0] = V0
    
    for mc in range(N):
        for t in range(T):
            z = np.random.randn(d)
            r = mu + L @ z
            portfolio_return = w @ r
            paths[mc, t + 1] = paths[mc, t] * (1 + portfolio_return)
    
    final_values = paths[:, -1]
    mean_path = paths.mean(axis=0)
    std_path = paths.std(axis=0)
    
    mean_final = final_values.mean()
    std_final = final_values.std()
    min_final = final_values.min()
    max_final = final_values.max()
    
    total_returns = (final_values - V0) / V0
    mean_return = total_returns.mean()
    
    skewness = stats.skew(total_returns)
    kurtosis = stats.kurtosis(total_returns, fisher=False)
    
    sorted_returns = np.sort(total_returns)
    var_index = int(N * 0.05)
    var95 = sorted_returns[var_index]
    cvar95 = sorted_returns[:var_index].mean()
    
    eigenvalues, eigenvectors = np.linalg.eig(Sigma)
    eigenvalues = np.real(eigenvalues)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    
    total_variance = eigenvalues.sum()
    variance_explained = (eigenvalues / total_variance) * 100
    spectral_radius = eigenvalues.max()
    
    portfolio_variance = w.T @ Sigma @ w
    portfolio_volatility = np.sqrt(portfolio_variance) * np.sqrt(252)
    
    return {
        'paths': paths,
        'mean_path': mean_path,
        'std_path': std_path,
        'final_values': final_values,
        'eigenvalues': eigenvalues,
        'variance_explained': variance_explained,
        'weights': w,
        'mean_final': mean_final,
        'std_final': std_final,
        'min_final': min_final,
        'max_final': max_final,
        'mean_return': mean_return * 100,
        'portfolio_volatility': portfolio_volatility * 100,
        'var95': var95 * 100,
        'cvar95': cvar95 * 100,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'spectral_radius': spectral_radius * 252 * 10000
    }

if 'results' not in st.session_state or run_button:
    with st.spinner("Running Monte Carlo simulation..."):
        st.session_state.results = run_simulation(num_assets, num_steps, num_mc, initial_value)

if 'results' in st.session_state:
    results = st.session_state.results
    
    st.markdown("---")
    st.header("Key Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mean Final Value", f"${results['mean_final']:,.2f}")
        st.metric("Std Dev", f"${results['std_final']:,.2f}")
    with col2:
        st.metric("Mean Return", f"{results['mean_return']:.2f}%")
        st.metric("Volatility (Ann.)", f"{results['portfolio_volatility']:.2f}%")
    with col3:
        st.metric("VaR (95%)", f"{results['var95']:.2f}%")
        st.metric("CVaR (95%)", f"{results['cvar95']:.2f}%")
    with col4:
        st.metric("Skewness", f"{results['skewness']:.3f}")
        st.metric("Kurtosis", f"{results['kurtosis']:.3f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Portfolio Value Evolution")
        st.caption("Sample paths showing mean trajectory with ±2σ confidence bands")
        
        fig = go.Figure()
        
        sample_paths = results['paths'][:10]
        for i, path in enumerate(sample_paths):
            fig.add_trace(go.Scatter(
                x=list(range(len(path))),
                y=path,
                mode='lines',
                line=dict(width=0.5),
                opacity=0.3,
                showlegend=False,
                hovertemplate='Day %{x}<br>Value: $%{y:,.2f}<extra></extra>'
            ))
        
        fig.add_trace(go.Scatter(
            x=list(range(len(results['mean_path']))),
            y=results['mean_path'] + 2 * results['std_path'],
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(len(results['mean_path']))),
            y=results['mean_path'] - 2 * results['std_path'],
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(99, 110, 250, 0.2)',
            name='±2σ',
            hoverinfo='skip'
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(len(results['mean_path']))),
            y=results['mean_path'],
            mode='lines',
            line=dict(color='rgb(99, 110, 250)', width=3),
            name='Mean',
            hovertemplate='Day %{x}<br>Mean: $%{y:,.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            height=400,
            xaxis_title="Trading Days",
            yaxis_title="Portfolio Value ($)",
            hovermode='x unified',
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Final Value Distribution")
        st.caption(f"Histogram of terminal portfolio values across {num_mc} Monte Carlo paths")
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=results['final_values'],
            nbinsx=30,
            name='Frequency',
            marker_color='rgb(99, 110, 250)',
            opacity=0.7,
            hovertemplate='Value: $%{x:,.2f}<br>Count: %{y}<extra></extra>'
        ))
        
        fig.add_vline(
            x=results['mean_final'],
            line_dash="dash",
            line_color="red",
            annotation_text="Mean",
            annotation_position="top"
        )
        
        fig.update_layout(
            height=400,
            xaxis_title="Final Portfolio Value ($)",
            yaxis_title="Frequency",
            showlegend=False,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Principal Components of Risk")
        st.caption(f"Eigenvalue decomposition of covariance matrix Σ. Spectral radius: {results['spectral_radius']:.2f}")
        
        eigen_df = pd.DataFrame({
            'Component': [f'PC{i+1}' for i in range(len(results['eigenvalues']))],
            'Eigenvalue': results['eigenvalues'] * 252 * 10000,
            'Variance Explained (%)': results['variance_explained']
        })
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Bar(
                x=eigen_df['Component'],
                y=eigen_df['Eigenvalue'],
                name='Eigenvalue',
                marker_color='rgb(99, 110, 250)',
                hovertemplate='%{x}<br>Eigenvalue: %{y:.2f}<extra></extra>'
            ),
            secondary_y=False
        )
        
        fig.add_trace(
            go.Scatter(
                x=eigen_df['Component'],
                y=eigen_df['Variance Explained (%)'],
                name='Variance Explained',
                line=dict(color='red', width=2),
                mode='lines+markers',
                hovertemplate='%{x}<br>Variance: %{y:.1f}%<extra></extra>'
            ),
            secondary_y=True
        )
        
        fig.update_xaxes(title_text="Principal Component")
        fig.update_yaxes(title_text="Eigenvalue (scaled)", secondary_y=False)
        fig.update_yaxes(title_text="Variance Explained (%)", secondary_y=True)
        
        fig.update_layout(
            height=400,
            hovermode='x unified',
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Portfolio Composition")
        
        weights_df = pd.DataFrame({
            'Asset': [f'Asset {i+1}' for i in range(len(results['weights']))],
            'Weight (%)': results['weights'] * 100
        })
        
        fig = go.Figure(data=[go.Pie(
            labels=weights_df['Asset'],
            values=weights_df['Weight (%)'],
            hole=0.4,
            hovertemplate='%{label}<br>%{value:.1f}%<extra></extra>'
        )])
        
        fig.update_layout(
            height=400,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.header("Analysis & Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Portfolio Composition**")
        st.write(f"This portfolio consists of {num_assets} assets with weights: [{', '.join([f'{w*100:.1f}%' for w in results['weights']])}]. The diversification helps reduce idiosyncratic risk, but correlated movements still expose the portfolio to systematic risk.")
        
        st.markdown("**Risk Decomposition**")
        st.write(f"The eigenvalue analysis reveals how risk is distributed across principal components. A large first eigenvalue indicates that most portfolio variance comes from a single systematic factor—meaning diversification benefits are limited. The spectral radius ({results['spectral_radius']:.2f}) measures maximum risk amplification along the dominant eigenvector.")
    
    with col2:
        st.markdown("**Tail Risk**")
        st.write(f"Value at Risk (VaR) of {results['var95']:.2f}% indicates that in 5% of scenarios, losses exceed this threshold. Conditional VaR (CVaR) of {results['cvar95']:.2f}% represents the expected loss in the worst 5% of cases—a more conservative risk measure that captures tail events better than VaR.")
        
        st.markdown("**Distribution Characteristics**")
        skew_desc = "indicates negative skew (left tail risk—more extreme losses than gains)" if results['skewness'] < 0 else "indicates positive skew (right tail—potential for outsized gains)"
        kurt_desc = "shows fat tails (higher probability of extreme events than normal distribution)" if results['kurtosis'] > 3 else "suggests thinner tails than normal distribution"
        st.write(f"Skewness of {results['skewness']:.3f} {skew_desc}. Kurtosis of {results['kurtosis']:.3f} {kurt_desc}.")
    
    st.markdown("---")
    st.markdown("**Mathematical Framework**")
    st.latex(r"r_{t+1} = \mu + \Sigma^{1/2}z_t \quad \text{where} \quad z \sim \mathcal{N}(0,I)")
    st.latex(r"V_{t+1} = V_t(1 + w^T r_{t+1})")
    st.latex(r"\Sigma = Q\Lambda Q^T \quad \text{(eigenvalue decomposition)}")