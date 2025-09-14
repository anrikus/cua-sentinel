"""
This is a basic example of how to use the CUA model along with the Responses API.
The code will run a loop taking screenshots and perform actions suggested by the model.
"""

import asyncio
import logging
import os
from pathlib import Path

import openai
from dotenv import load_dotenv

from . import cua, local_computer


async def main():
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)

    # Load configuration from environment variables with defaults
    instructions = os.getenv("INSTRUCTIONS")
    model = os.getenv("MODEL", "computer-use-preview")
    autoplay = bool(os.getenv("AUTOPLAY"))

    client = openai.AsyncAzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2025-03-01-preview",
    )

    # Computer is used to take screenshots and send keystrokes or mouse clicks
    computer = local_computer.LocalComputer()

    # Scaler is used to resize the screen to a smaller size
    computer = cua.Scaler(computer, (1024, 768))

    # Agent to run the CUA model and keep track of state
    agent = cua.Agent(client, model, computer)

    # Get the user request
    if instructions:
        user_input = instructions
    else:
        user_input = input("Please enter the initial task: ")

    logger.info(f"User: {user_input}")
    agent.start_task()
    while True:
        if not user_input and agent.requires_user_input:
            logger.info("")
            user_input = input("User: ")
        await agent.continue_task(user_input)
        user_input = ""

        if agent.requires_consent and not autoplay:
            input("Press Enter to run computer tool...")
        elif agent.pending_safety_checks and not autoplay:
            logger.info(f"Safety checks: {agent.pending_safety_checks}")
            input("Press Enter to acknowledge and continue...")

        if agent.reasoning_summary:
            logger.info("")
            logger.info(f"Action: {agent.reasoning_summary}")

        for action, action_args in agent.actions:
            logger.info(f"  {action} {action_args}")

        if agent.messages:
            logger.info("")
            logger.info(f"Agent: {''.join(agent.messages)}")


if __name__ == "__main__":
    asyncio.run(main())
