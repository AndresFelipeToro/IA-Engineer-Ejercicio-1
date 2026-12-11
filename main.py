import asyncio
import time


async def gpt_4_call(
    prompt: str, sem: asyncio.Semaphore, started_at: float
) -> dict[str, str | bool]:
    async with sem:
        print(f"{time.perf_counter() - started_at:.2f}s - Inicia GPT-4: {prompt}")
        await asyncio.sleep(0.6)
        print(f"{time.perf_counter() - started_at:.2f}s - Termina GPT-4: {prompt}")
        return {"model": "gpt-4", "prompt": prompt, "ok": True}


async def claude_3_call(
    prompt: str, sem: asyncio.Semaphore, started_at: float
) -> dict[str, str | bool]:
    async with sem:
        print(f"{time.perf_counter() - started_at:.2f}s - Inicia Claude 3: {prompt}")
        await asyncio.sleep(0.9)
        print(f"{time.perf_counter() - started_at:.2f}s - Termina Claude 3: {prompt}")
        return {"model": "claude-3", "prompt": prompt, "ok": True}


async def local_llama_call(
    prompt: str, sem: asyncio.Semaphore, started_at: float
) -> dict[str, str | bool]:
    async with sem:
        print(f"{time.perf_counter() - started_at:.2f}s - Inicia Llama local: {prompt}")
        await asyncio.sleep(1.2)
        print(f"{time.perf_counter() - started_at:.2f}s - Termina Llama local: {prompt}")
        return {"model": "local-llama", "prompt": prompt, "ok": True}


async def main() -> None:
    sem = asyncio.Semaphore(2)
    model_calls = (gpt_4_call, claude_3_call, local_llama_call)
    started_at = time.perf_counter()
    calls = [
        model_calls[i % len(model_calls)](f"simulacion_{i + 1}", sem, started_at)
        for i in range(10)
    ]

    try:
        async with asyncio.timeout(2):
            results = await asyncio.gather(*calls)
    except TimeoutError:
        print("Error: el lote supero el limite total de 2 segundos.")
        return

    print(f"Completadas: {len(results)}")


if __name__ == "__main__":
    asyncio.run(main())
