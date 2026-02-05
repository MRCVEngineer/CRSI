/**
 * CRSI Trading Strategy Dashboard
 * ============================================================================
 * A comprehensive visualization dashboard for the Connors RSI (CRSI) mean
 * reversion trading strategy. Displays candlestick charts, indicator overlays,
 * trade markers, and interactive filtering capabilities.
 *
 * Dependencies: TradingView Lightweight Charts (loaded via HTML)
 * ============================================================================
 */

console.log('=== CRSI Dashboard Script Loading v3 ===');

// =============================================================================
// GLOBAL STATE
// =============================================================================

let priceChart = null;
let crsiChart = null;
let candlestickSeries = null;
let ema200Series = null;
let crsiSeries = null;
let markerData = [];
let allTrades = [];
let filteredTrades = [];
let ohlcData = [];
let strategyData = null;

// Dynamic series for trade price lines
let entryPriceLines = [];
let exitPriceLines = [];

// Chart configuration
const CHART_CONFIG = {
    ema: {
        color: '#FFD700',
        lineWidth: 2
    },
    crsi: {
        color: '#2196F3',
        lineWidth: 2,
        oversoldLevel: 35,
        overboughtLevel: 85,
        oversoldColor: 'rgba(76, 175, 80, 0.2)',
        overboughtColor: 'rgba(244, 67, 54, 0.2)'
    },
    markers: {
        longEntry: { color: '#4CAF50', shape: 'arrowUp' },
        shortEntry: { color: '#F44336', shape: 'arrowDown' },
        exit: { color: '#9E9E9E', shape: 'circle' }
    },
    theme: {
        background: '#1E1E1E',
        textColor: '#D4D4D4',
        gridColor: '#333333',
        crosshairColor: '#758696'
    }
};

// =============================================================================
// DATA LOADING
// =============================================================================

/**
 * Parse CSV data into structured OHLC format
 * @param {string} csvText - Raw CSV text content
 * @returns {Array} Array of OHLC objects with time as Unix timestamp
 */
function parseCSV(csvText) {
    // Handle both Windows (\r\n) and Unix (\n) line endings
    const lines = csvText.trim().replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
    const headers = lines[0].split(',').map(h => h.trim());

    // Find column indices
    const timeIdx = headers.indexOf('time');
    const openIdx = headers.indexOf('open');
    const highIdx = headers.indexOf('high');
    const lowIdx = headers.indexOf('low');
    const closeIdx = headers.indexOf('close');

    const data = [];

    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',');
        if (values.length < 5) continue;

        const time = parseInt(values[timeIdx]);
        const open = parseFloat(values[openIdx]);
        const high = parseFloat(values[highIdx]);
        const low = parseFloat(values[lowIdx]);
        const close = parseFloat(values[closeIdx]);

        // Skip invalid data
        if (isNaN(time) || isNaN(open) || isNaN(high) || isNaN(low) || isNaN(close)) {
            continue;
        }

        data.push({ time, open, high, low, close });
    }

    // Sort by time ascending
    data.sort((a, b) => a.time - b.time);

    return data;
}

/**
 * Load and parse OHLC data from CSV file
 * @returns {Promise<Array>} Promise resolving to OHLC data array
 */
async function loadOHLCData() {
    try {
        console.log('Fetching data.csv...');
        const response = await fetch('data.csv');
        console.log('data.csv response status:', response.status);
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        const csvText = await response.text();
        console.log('CSV text length:', csvText.length);
        console.log('CSV first 200 chars:', csvText.substring(0, 200));
        const parsed = parseCSV(csvText);
        console.log('Parsed OHLC data:', parsed.length, 'bars');
        if (parsed.length > 0) {
            console.log('First bar:', parsed[0]);
            console.log('Last bar:', parsed[parsed.length - 1]);
        }
        return parsed;
    } catch (error) {
        console.error('Error loading OHLC data:', error);
        showError('Failed to load OHLC data. Please ensure data.csv exists.');
        return [];
    }
}

/**
 * Load strategy data including trades and indicators from JSON
 * @returns {Promise<Object>} Promise resolving to strategy data object
 */
async function loadStrategyData() {
    try {
        const response = await fetch('strategy_data.json');
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        return await response.json();
    } catch (error) {
        console.error('Error loading strategy data:', error);
        showError('Failed to load strategy data. Please ensure strategy_data.json exists.');
        return null;
    }
}

/**
 * Display error message to user
 * @param {string} message - Error message to display
 */
function showError(message) {
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-message';
    errorDiv.textContent = message;
    errorDiv.style.cssText = `
        position: fixed;
        top: 20px;
        left: 50%;
        transform: translateX(-50%);
        background: #F44336;
        color: white;
        padding: 15px 30px;
        border-radius: 4px;
        z-index: 1000;
        font-weight: bold;
    `;
    document.body.appendChild(errorDiv);

    setTimeout(() => errorDiv.remove(), 5000);
}

// =============================================================================
// CHART INITIALIZATION
// =============================================================================

/**
 * Initialize the main price chart with candlesticks
 */
function initPriceChart() {
    const chartContainer = document.getElementById('price-chart');
    if (!chartContainer) {
        console.error('Price chart container not found');
        return;
    }

    const width = chartContainer.clientWidth || 800;
    const height = chartContainer.clientHeight || 400;
    console.log('Price chart container dimensions:', width, 'x', height);

    priceChart = LightweightCharts.createChart(chartContainer, {
        width: width,
        height: height,
        layout: {
            background: { type: 'solid', color: CHART_CONFIG.theme.background },
            textColor: CHART_CONFIG.theme.textColor
        },
        grid: {
            vertLines: { color: CHART_CONFIG.theme.gridColor },
            horzLines: { color: CHART_CONFIG.theme.gridColor }
        },
        crosshair: {
            mode: LightweightCharts.CrosshairMode.Normal,
            vertLine: { color: CHART_CONFIG.theme.crosshairColor },
            horzLine: { color: CHART_CONFIG.theme.crosshairColor }
        },
        timeScale: {
            borderColor: CHART_CONFIG.theme.gridColor,
            timeVisible: true,
            secondsVisible: false
        },
        rightPriceScale: {
            borderColor: CHART_CONFIG.theme.gridColor
        }
    });

    // Create candlestick series
    candlestickSeries = priceChart.addCandlestickSeries({
        upColor: '#4CAF50',
        downColor: '#F44336',
        borderDownColor: '#F44336',
        borderUpColor: '#4CAF50',
        wickDownColor: '#F44336',
        wickUpColor: '#4CAF50'
    });

    // Create EMA200 line series
    ema200Series = priceChart.addLineSeries({
        color: CHART_CONFIG.ema.color,
        lineWidth: CHART_CONFIG.ema.lineWidth,
        title: 'EMA(200)',
        priceLineVisible: false
    });
}

/**
 * Initialize the CRSI indicator chart
 */
function initCRSIChart() {
    const chartContainer = document.getElementById('crsi-chart');
    if (!chartContainer) {
        console.error('CRSI chart container not found');
        return;
    }

    const width = chartContainer.clientWidth || 800;
    const height = chartContainer.clientHeight || 150;
    console.log('CRSI chart container dimensions:', width, 'x', height);

    crsiChart = LightweightCharts.createChart(chartContainer, {
        width: width,
        height: height,
        layout: {
            background: { type: 'solid', color: CHART_CONFIG.theme.background },
            textColor: CHART_CONFIG.theme.textColor
        },
        grid: {
            vertLines: { color: CHART_CONFIG.theme.gridColor },
            horzLines: { color: CHART_CONFIG.theme.gridColor }
        },
        crosshair: {
            mode: LightweightCharts.CrosshairMode.Normal,
            vertLine: { color: CHART_CONFIG.theme.crosshairColor },
            horzLine: { color: CHART_CONFIG.theme.crosshairColor }
        },
        timeScale: {
            borderColor: CHART_CONFIG.theme.gridColor,
            timeVisible: true,
            secondsVisible: false
        },
        rightPriceScale: {
            borderColor: CHART_CONFIG.theme.gridColor,
            scaleMargins: { top: 0.1, bottom: 0.1 }
        }
    });

    // Create CRSI line series
    crsiSeries = crsiChart.addLineSeries({
        color: CHART_CONFIG.crsi.color,
        lineWidth: 2,
        title: 'CRSI',
        priceLineVisible: true,
        lastValueVisible: true
    });
}

/**
 * Sync crosshairs between price and CRSI charts
 */
function syncChartCrosshairs() {
    if (!priceChart || !crsiChart) return;

    let isSyncing = false;

    // Sync time scale (zoom/pan) between charts
    priceChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (isSyncing || !range) return;
        isSyncing = true;
        crsiChart.timeScale().setVisibleLogicalRange(range);
        isSyncing = false;
    });

    crsiChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (isSyncing || !range) return;
        isSyncing = true;
        priceChart.timeScale().setVisibleLogicalRange(range);
        isSyncing = false;
    });

    // Sync crosshairs
    priceChart.subscribeCrosshairMove((param) => {
        if (param.time) {
            crsiChart.setCrosshairPosition(50, param.time, crsiSeries);
        }
    });

    crsiChart.subscribeCrosshairMove((param) => {
        if (param.time) {
            const ohlc = ohlcData.find(d => d.time === param.time);
            if (ohlc) {
                priceChart.setCrosshairPosition(ohlc.close, param.time, candlestickSeries);
            }
        }
    });
}

// =============================================================================
// DATA RENDERING
// =============================================================================

/**
 * Render OHLC candlestick data to the price chart
 * @param {Array} data - OHLC data array
 */
function renderCandlestickData(data) {
    console.log('renderCandlestickData called with', data.length, 'bars');
    console.log('candlestickSeries exists:', !!candlestickSeries);

    if (!candlestickSeries || !data.length) {
        console.error('Cannot render: candlestickSeries=', candlestickSeries, 'data.length=', data.length);
        return;
    }

    console.log('First 3 bars:', JSON.stringify(data.slice(0, 3)));
    console.log('Last bar:', JSON.stringify(data[data.length - 1]));

    try {
        candlestickSeries.setData(data);
        console.log('setData completed successfully');
        priceChart.timeScale().fitContent();
        console.log('fitContent completed');
    } catch (err) {
        console.error('Error rendering candlestick data:', err);
    }
}

/**
 * Render EMA200 indicator on price chart
 * @param {Array} emaData - Array of {time, value} objects
 */
function renderEMA200(emaData) {
    if (!ema200Series || !emaData || !emaData.length) return;

    // Filter out invalid values
    const validData = emaData.filter(d => d.value !== null && !isNaN(d.value));
    ema200Series.setData(validData);
}

/**
 * Render CRSI indicator on the CRSI chart
 * @param {Array} crsiData - Array of {time, value} objects
 */
function renderCRSI(crsiData) {
    console.log('renderCRSI called with', crsiData ? crsiData.length : 0, 'points');
    console.log('crsiSeries exists:', !!crsiSeries);
    console.log('crsiChart exists:', !!crsiChart);

    if (!crsiSeries || !crsiData || !crsiData.length) {
        console.error('Cannot render CRSI:', !crsiSeries ? 'no series' : 'no data');
        return;
    }

    // Filter out invalid values
    const validData = crsiData.filter(d => d.value !== null && !isNaN(d.value));
    console.log('Valid CRSI data points:', validData.length);
    console.log('CRSI sample:', JSON.stringify(validData.slice(0, 3)));

    try {
        crsiSeries.setData(validData);
        crsiChart.timeScale().fitContent();
        console.log('CRSI data set successfully');
    } catch (err) {
        console.error('Error setting CRSI data:', err);
    }

    crsiChart.timeScale().fitContent();
}

/**
 * Generate trade markers for the price chart
 * @param {Array} trades - Array of trade objects
 * @returns {Array} Array of marker objects for LightweightCharts
 */
function clearTradePriceLines() {
    entryPriceLines.forEach(series => {
        try { priceChart.removeSeries(series); } catch (e) {}
    });
    entryPriceLines = [];

    exitPriceLines.forEach(series => {
        try { priceChart.removeSeries(series); } catch (e) {}
    });
    exitPriceLines = [];
}

function generateTradeMarkers(trades) {
    const markers = [];

    // Clear old price lines
    clearTradePriceLines();

    trades.forEach((trade, idx) => {
        const entryTime = trade.entry_time;
        const exitTime = trade.exit_time;
        const entryPrice = parseFloat(trade.entry_price);
        const exitPrice = parseFloat(trade.exit_price);
        const pnl = parseFloat(trade.pnl_pct);
        const isWin = pnl >= 0;

        // Exit reason: "time" = max hold reached, "signal" = CRSI threshold
        const exitReason = trade.exit_reason === 'time' ? 'TIME' : 'CRSI';

        // Entry marker with price
        if (trade.direction === 'long') {
            markers.push({
                time: entryTime,
                position: 'belowBar',
                color: '#58a6ff',
                shape: 'arrowUp',
                text: `L @$${entryPrice.toFixed(0)}`
            });
        } else {
            markers.push({
                time: entryTime,
                position: 'aboveBar',
                color: '#f0883e',
                shape: 'arrowDown',
                text: `S @$${entryPrice.toFixed(0)}`
            });
        }

        // Exit marker with price, PnL and reason
        markers.push({
            time: exitTime,
            position: trade.direction === 'long' ? 'aboveBar' : 'belowBar',
            color: isWin ? '#3fb950' : '#f85149',
            shape: 'circle',
            text: `${isWin ? '+' : ''}${pnl.toFixed(1)}% (${exitReason})`
        });

        // Entry price line (blue dotted) - horizontal line from entry to exit
        const entryLine = priceChart.addLineSeries({
            color: '#58a6ff',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dotted,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
        });
        entryLine.setData([
            { time: entryTime, value: entryPrice },
            { time: exitTime, value: entryPrice },
        ]);
        entryPriceLines.push(entryLine);

        // Exit price line (green/red dotted)
        const exitLine = priceChart.addLineSeries({
            color: isWin ? '#3fb950' : '#f85149',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dotted,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
        });
        exitLine.setData([
            { time: entryTime, value: exitPrice },
            { time: exitTime, value: exitPrice },
        ]);
        exitPriceLines.push(exitLine);
    });

    // Sort markers by time
    markers.sort((a, b) => a.time - b.time);

    return markers;
}

/**
 * Render trade markers on the price chart
 * @param {Array} trades - Array of trade objects
 */
function renderTradeMarkers(trades) {
    if (!candlestickSeries) return;

    markerData = generateTradeMarkers(trades);
    candlestickSeries.setMarkers(markerData);
}

// =============================================================================
// TRADE LIST MANAGEMENT
// =============================================================================

/**
 * Populate the trade list in the side panel
 * @param {Array} trades - Array of trade objects
 */
function populateTradeList(trades) {
    const tradeListContainer = document.getElementById('trade-list');
    if (!tradeListContainer) return;

    tradeListContainer.innerHTML = '';

    if (trades.length === 0) {
        tradeListContainer.innerHTML = '<div class="no-trades">No trades match the current filters</div>';
        return;
    }

    trades.forEach((trade, index) => {
        const tradeEl = document.createElement('div');
        tradeEl.className = 'trade-item';
        tradeEl.dataset.index = index;

        const pnl = parseFloat(trade.pnl_pct);
        const pnlClass = pnl >= 0 ? 'positive' : 'negative';
        const directionClass = trade.direction === 'long' ? 'long' : 'short';
        const directionSymbol = trade.direction === 'long' ? '\u25B2' : '\u25BC';

        tradeEl.innerHTML = `
            <div class="trade-header">
                <span class="trade-direction ${directionClass}">${directionSymbol} ${trade.direction.toUpperCase()}</span>
                <span class="trade-pnl ${pnlClass}">${pnl >= 0 ? '+' : ''}${pnl.toFixed(2)}%</span>
            </div>
            <div class="trade-details">
                <div class="trade-price">
                    <span>Entry: $${parseFloat(trade.entry_price).toLocaleString('en-US', {minimumFractionDigits: 2})}</span>
                    <span>Exit: $${parseFloat(trade.exit_price).toLocaleString('en-US', {minimumFractionDigits: 2})}</span>
                </div>
                <div class="trade-meta">
                    <span>Bars: ${trade.bars_held}</span>
                    <span>CRSI: ${parseFloat(trade.crsi_at_entry).toFixed(1)}</span>
                </div>
                <div class="trade-time">
                    ${formatDateTime(trade.entry_time)}
                </div>
            </div>
        `;

        // Click handler to zoom to trade
        tradeEl.addEventListener('click', () => {
            zoomToTrade(trade);
            highlightTrade(tradeEl);
        });

        tradeListContainer.appendChild(tradeEl);
    });
}

/**
 * Format datetime string for display
 * @param {string} dateTimeStr - ISO datetime string
 * @returns {string} Formatted datetime string
 */
function formatDateTime(timestamp) {
    // Handle Unix timestamp (seconds) - convert to milliseconds
    const ms = typeof timestamp === 'number' ? timestamp * 1000 : new Date(timestamp).getTime();
    const date = new Date(ms);
    return date.toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
    });
}

/**
 * Zoom chart to show a specific trade
 * @param {Object} trade - Trade object
 */
function zoomToTrade(trade) {
    if (!priceChart) return;

    // entry_time and exit_time are already Unix timestamps in seconds
    const entryTime = trade.entry_time;
    const exitTime = trade.exit_time;

    // Add padding around the trade
    const padding = (exitTime - entryTime) * 2;
    const from = entryTime - padding;
    const to = exitTime + padding;

    priceChart.timeScale().setVisibleRange({ from, to });

    if (crsiChart) {
        crsiChart.timeScale().setVisibleRange({ from, to });
    }
}

/**
 * Highlight selected trade in the list
 * @param {HTMLElement} tradeEl - Trade element to highlight
 */
function highlightTrade(tradeEl) {
    // Remove highlight from all trades
    document.querySelectorAll('.trade-item').forEach(el => {
        el.classList.remove('highlighted');
    });

    // Add highlight to selected trade
    tradeEl.classList.add('highlighted');
}

// =============================================================================
// FILTERING
// =============================================================================

/**
 * Apply filters to trades and update display
 */
function applyFilters() {
    const directionFilter = document.getElementById('direction-filter')?.value || 'both';
    const minPnlFilter = parseFloat(document.getElementById('min-pnl-filter')?.value) || -Infinity;

    filteredTrades = allTrades.filter(trade => {
        // Direction filter
        if (directionFilter !== 'both' && trade.direction !== directionFilter) {
            return false;
        }

        // Minimum PnL filter
        if (parseFloat(trade.pnl_pct) < minPnlFilter) {
            return false;
        }

        return true;
    });

    // Update displays
    populateTradeList(filteredTrades);
    renderTradeMarkers(filteredTrades);
    updateStats(filteredTrades);
}

/**
 * Toggle EMA visibility
 */
function toggleEMA() {
    const isVisible = document.getElementById('toggle-ema')?.checked ?? true;

    if (ema200Series) {
        ema200Series.applyOptions({
            visible: isVisible
        });
    }
}

/**
 * Toggle CRSI chart visibility
 */
function toggleCRSI() {
    const isVisible = document.getElementById('toggle-crsi')?.checked ?? true;
    const crsiContainer = document.getElementById('crsi-chart');

    if (crsiContainer) {
        crsiContainer.style.display = isVisible ? 'block' : 'none';
    }

    // Resize charts after toggle
    handleResize();
}

// =============================================================================
// STATISTICS
// =============================================================================

/**
 * Calculate and update summary statistics
 * @param {Array} trades - Array of trade objects to calculate stats for
 */
function updateStats(trades) {
    if (!trades || trades.length === 0) {
        setStatsToZero();
        return;
    }

    // Calculate statistics
    const totalTrades = trades.length;
    const winningTrades = trades.filter(t => parseFloat(t.pnl_pct) > 0).length;
    const losingTrades = trades.filter(t => parseFloat(t.pnl_pct) < 0).length;
    const winRate = (winningTrades / totalTrades) * 100;

    const pnls = trades.map(t => parseFloat(t.pnl_pct));
    const totalReturn = pnls.reduce((sum, pnl) => sum + pnl, 0);
    const avgReturn = totalReturn / totalTrades;

    const winningPnls = pnls.filter(p => p > 0);
    const losingPnls = pnls.filter(p => p < 0);

    const avgWin = winningPnls.length > 0
        ? winningPnls.reduce((sum, p) => sum + p, 0) / winningPnls.length
        : 0;
    const avgLoss = losingPnls.length > 0
        ? losingPnls.reduce((sum, p) => sum + p, 0) / losingPnls.length
        : 0;

    const profitFactor = avgLoss !== 0
        ? Math.abs(winningPnls.reduce((sum, p) => sum + p, 0) / losingPnls.reduce((sum, p) => sum + p, 0))
        : Infinity;

    const maxWin = Math.max(...pnls);
    const maxLoss = Math.min(...pnls);

    const barsHeld = trades.map(t => parseInt(t.bars_held));
    const avgBarsHeld = barsHeld.reduce((sum, b) => sum + b, 0) / totalTrades;

    // Long/Short breakdown
    const longTrades = trades.filter(t => t.direction === 'long');
    const shortTrades = trades.filter(t => t.direction === 'short');

    const longWinRate = longTrades.length > 0
        ? (longTrades.filter(t => parseFloat(t.pnl_pct) > 0).length / longTrades.length) * 100
        : 0;
    const shortWinRate = shortTrades.length > 0
        ? (shortTrades.filter(t => parseFloat(t.pnl_pct) > 0).length / shortTrades.length) * 100
        : 0;

    // Update DOM elements
    updateStatElement('total-trades', totalTrades);
    updateStatElement('win-rate', `${winRate.toFixed(1)}%`);
    updateStatElement('total-return', `${totalReturn >= 0 ? '+' : ''}${totalReturn.toFixed(2)}%`, totalReturn >= 0);
    updateStatElement('avg-return', `${avgReturn >= 0 ? '+' : ''}${avgReturn.toFixed(2)}%`, avgReturn >= 0);
    updateStatElement('avg-win', `+${avgWin.toFixed(2)}%`, true);
    updateStatElement('avg-loss', `${avgLoss.toFixed(2)}%`, false);
    updateStatElement('profit-factor', profitFactor === Infinity ? 'N/A' : profitFactor.toFixed(2));
    updateStatElement('max-win', `+${maxWin.toFixed(2)}%`, true);
    updateStatElement('max-loss', `${maxLoss.toFixed(2)}%`, false);
    updateStatElement('avg-bars', avgBarsHeld.toFixed(1));
    updateStatElement('long-trades', longTrades.length);
    updateStatElement('short-trades', shortTrades.length);
    updateStatElement('long-win-rate', `${longWinRate.toFixed(1)}%`);
    updateStatElement('short-win-rate', `${shortWinRate.toFixed(1)}%`);
}

/**
 * Update a stat element's value and styling
 * @param {string} id - Element ID
 * @param {string|number} value - Value to display
 * @param {boolean} isPositive - Whether to style as positive
 */
function updateStatElement(id, value, isPositive = null) {
    const element = document.getElementById(id);
    if (!element) return;

    element.textContent = value;

    if (isPositive !== null) {
        element.className = isPositive ? 'stat-value positive' : 'stat-value negative';
    }
}

/**
 * Reset all stats to zero/default values
 */
function setStatsToZero() {
    updateStatElement('total-trades', 0);
    updateStatElement('win-rate', '0%');
    updateStatElement('total-return', '0%');
    updateStatElement('avg-return', '0%');
    updateStatElement('avg-win', '0%');
    updateStatElement('avg-loss', '0%');
    updateStatElement('profit-factor', 'N/A');
    updateStatElement('max-win', '0%');
    updateStatElement('max-loss', '0%');
    updateStatElement('avg-bars', '0');
    updateStatElement('long-trades', 0);
    updateStatElement('short-trades', 0);
    updateStatElement('long-win-rate', '0%');
    updateStatElement('short-win-rate', '0%');
}

// =============================================================================
// RESPONSIVE HANDLING
// =============================================================================

/**
 * Handle window resize events
 */
function handleResize() {
    const priceContainer = document.getElementById('price-chart');
    const crsiContainer = document.getElementById('crsi-chart');

    if (priceChart && priceContainer) {
        priceChart.applyOptions({
            width: priceContainer.clientWidth,
            height: priceContainer.clientHeight
        });
    }

    if (crsiChart && crsiContainer && crsiContainer.style.display !== 'none') {
        crsiChart.applyOptions({
            width: crsiContainer.clientWidth,
            height: crsiContainer.clientHeight
        });
    }
}

// =============================================================================
// EVENT LISTENERS
// =============================================================================

/**
 * Set up all event listeners
 */
function setupEventListeners() {
    // Filter listeners
    const directionFilter = document.getElementById('direction-filter');
    if (directionFilter) {
        directionFilter.addEventListener('change', applyFilters);
    }

    const minPnlFilter = document.getElementById('min-pnl-filter');
    if (minPnlFilter) {
        minPnlFilter.addEventListener('input', debounce(applyFilters, 300));
    }

    // Toggle listeners
    const toggleEmaCheckbox = document.getElementById('toggle-ema');
    if (toggleEmaCheckbox) {
        toggleEmaCheckbox.addEventListener('change', toggleEMA);
    }

    const toggleCrsiCheckbox = document.getElementById('toggle-crsi');
    if (toggleCrsiCheckbox) {
        toggleCrsiCheckbox.addEventListener('change', toggleCRSI);
    }

    // Reset filters button
    const resetFiltersBtn = document.getElementById('reset-filters');
    if (resetFiltersBtn) {
        resetFiltersBtn.addEventListener('click', resetFilters);
    }

    // Window resize
    window.addEventListener('resize', debounce(handleResize, 150));
}

/**
 * Reset all filters to default values
 */
function resetFilters() {
    const directionFilter = document.getElementById('direction-filter');
    if (directionFilter) directionFilter.value = 'both';

    const minPnlFilter = document.getElementById('min-pnl-filter');
    if (minPnlFilter) minPnlFilter.value = '';

    const toggleEma = document.getElementById('toggle-ema');
    if (toggleEma) toggleEma.checked = true;

    const toggleCrsi = document.getElementById('toggle-crsi');
    if (toggleCrsi) toggleCrsi.checked = true;

    toggleEMA();
    toggleCRSI();
    applyFilters();
}

/**
 * Debounce utility function
 * @param {Function} func - Function to debounce
 * @param {number} wait - Debounce delay in ms
 * @returns {Function} Debounced function
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// =============================================================================
// INITIALIZATION
// =============================================================================

/**
 * Main initialization function
 */
async function init() {
    console.log('Initializing CRSI Dashboard v2...');

    try {
        // Initialize charts
        console.log('Initializing price chart...');
        initPriceChart();
        console.log('Price chart initialized:', priceChart ? 'OK' : 'FAILED');

        console.log('Initializing CRSI chart...');
        initCRSIChart();
        console.log('CRSI chart initialized:', crsiChart ? 'OK' : 'FAILED');

        // Load data in parallel
        console.log('Loading data...');
        const [ohlc, strategy] = await Promise.all([
            loadOHLCData(),
            loadStrategyData()
        ]);

        ohlcData = ohlc;
        strategyData = strategy;

        console.log('OHLC data loaded:', ohlc ? ohlc.length + ' bars' : 'NULL');
        console.log('Strategy data loaded:', strategy ? 'OK' : 'NULL');
        if (strategy) {
            console.log('Strategy meta:', strategy.meta);
            console.log('Indicators count:', strategy.indicators ? strategy.indicators.length : 0);
            console.log('Trades count:', strategy.trades ? strategy.trades.length : 0);
        }

        if (ohlcData.length === 0) {
            console.error('No OHLC data loaded');
            return;
        }

        // Render OHLC data
        console.log('Rendering candlestick data...');
        renderCandlestickData(ohlcData);
        console.log('Candlestick data rendered');

        if (strategyData) {
            // Extract and transform indicators from array format
            // JSON has: indicators: [{time, crsi, ema_200, close}, ...]
            // We need: separate arrays of {time, value}
            if (strategyData.indicators && Array.isArray(strategyData.indicators)) {
                const ema200Data = strategyData.indicators
                    .filter(d => d.ema_200 !== null && d.ema_200 !== undefined)
                    .map(d => ({ time: d.time, value: d.ema_200 }));

                const crsiData = strategyData.indicators
                    .filter(d => d.crsi !== null && d.crsi !== undefined)
                    .map(d => ({ time: d.time, value: d.crsi }));

                if (ema200Data.length > 0) {
                    renderEMA200(ema200Data);
                }
                if (crsiData.length > 0) {
                    renderCRSI(crsiData);
                }
            }

            // Update stats from metadata
            if (strategyData.meta) {
                document.getElementById('stat-total-trades').textContent = strategyData.meta.total_trades || '--';
                document.getElementById('stat-win-rate').textContent = `${strategyData.meta.win_rate || 0}%`;
                document.getElementById('stat-total-return').textContent = `+${strategyData.meta.total_return || 0}%`;
                document.getElementById('stat-sharpe').textContent = strategyData.meta.sharpe_ratio || '--';
                document.getElementById('stat-max-dd').textContent = `${strategyData.meta.max_drawdown || 0}%`;
            }

            // Extract and render trades
            if (strategyData.trades) {
                allTrades = strategyData.trades;
                filteredTrades = [...allTrades];
                populateTradeList(filteredTrades);
                renderTradeMarkers(filteredTrades);
            }
        }

        // Sync crosshairs
        syncChartCrosshairs();

        // Set up event listeners
        setupEventListeners();

        // Fit content to show all data
        if (priceChart) {
            priceChart.timeScale().fitContent();
        }
        if (crsiChart) {
            crsiChart.timeScale().fitContent();
        }

        console.log('CRSI Dashboard initialized successfully');
        console.log(`Loaded ${ohlcData.length} OHLC bars and ${allTrades.length} trades`);

    } catch (error) {
        console.error('Error initializing dashboard:', error);
        showError('Failed to initialize dashboard. Check console for details.');
    }
}

// Start initialization when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}

// =============================================================================
// EXPORTS (for testing/debugging)
// =============================================================================

// Expose functions globally for debugging
window.CRSIDashboard = {
    applyFilters,
    resetFilters,
    zoomToTrade,
    updateStats,
    toggleEMA,
    toggleCRSI,
    getData: () => ({ ohlcData, strategyData, allTrades, filteredTrades })
};
