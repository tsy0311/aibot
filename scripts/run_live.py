#!/usr/bin/env python3
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import config
from src.agents.orchestrator import TradingOrchestrator
from loguru import logger

async def main():
    """Main entry point for live trading"""
    
    logger.info("Starting AI Forex Trading Bot")
    logger.info(f"Initial Capital: ${config.INITIAL_CAPITAL:,.2f}")
    logger.info(f"Target Win Rate: {config.WIN_RATE_TARGET:.1%}")
    
    # Initialize orchestrator
    orchestrator = TradingOrchestrator(config)
    
    try:
        # Start trading
        await orchestrator.start()
        
    except KeyboardInterrupt:
        logger.info("Shutdown signal received")
        orchestrator.stop()
        
        # Print final metrics
        metrics = orchestrator.get_performance_metrics()
        logger.info("Final Performance Metrics:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value}")
            
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        orchestrator.stop()
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())