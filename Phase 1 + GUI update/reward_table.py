import config

# reward table: what the agent gets for each event
REWARD_TABLE = {
    "each step": config.STEP_COST_REWARD,
    "each point of forest lost": config.FOREST_HEALTH_LOSS_REWARD,
    "end: 100 x fraction of forest saved": config.EXTINGUISH_END_BONUS,
}

if __name__ == "__main__":
    for event, value in REWARD_TABLE.items():
        print(event, ":", value)
