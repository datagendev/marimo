/* Copyright 2026 Marimo. All rights reserved. */

import { renderHook, waitFor } from "@testing-library/react";
import { createStore, Provider } from "jotai";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { deleteStoredChats, useChatPersistence } from "../chat-persistence";
import { type Chat, type ChatId, chatStateAtom } from "../state";

vi.mock("@/core/runtime/config", () => ({
  getRuntimeManager: () => ({
    formatHttpURL: ({ path }: { path: string }) =>
      new URL(path, "http://runtime.test/"),
    headers: () => ({ "Marimo-Session-Id": "s_abc123" }),
  }),
}));

const ID = "c1" as ChatId;
const message = {
  id: "m1",
  role: "user",
  parts: [{ type: "text", text: "hi" }],
};

describe("useChatPersistence", () => {
  const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
    const { pathname } = new URL(url);
    if (pathname === "/api/chat_history/chats") {
      return Response.json({
        activeChatId: null,
        chats: [{ id: ID, title: "Sales", updatedAt: 5 }],
      });
    }
    return Response.json({
      id: ID,
      title: "Sales",
      messages: [message],
      createdAt: 1,
      updatedAt: 5,
    });
  });

  beforeEach(() => {
    localStorage.clear();
    fetchMock.mockClear();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("lists stored chats, loads one when opened, and does not write it back", async () => {
    const store = createStore();
    const wrapper = ({ children }: { children: ReactNode }) => (
      <Provider store={store}>{children}</Provider>
    );
    renderHook(() => useChatPersistence(), { wrapper });

    await waitFor(() =>
      expect(store.get(chatStateAtom).chats.get(ID)?.title).toBe("Sales"),
    );
    expect(store.get(chatStateAtom).chats.get(ID)?.messages).toEqual([]);

    store.set(chatStateAtom, (prev) => ({ ...prev, activeChatId: ID }));
    await waitFor(() =>
      expect(store.get(chatStateAtom).chats.get(ID)?.messages).toEqual([
        message,
      ]),
    );

    await new Promise((resolve) => setTimeout(resolve, 700));
    const chatWrites = fetchMock.mock.calls.filter(
      ([url, init]) => init?.method === "POST" && url.endsWith(`/chats/${ID}`),
    );
    expect(chatWrites).toEqual([]);
  });

  it("fetches the body of an open chat that is newer in the history", async () => {
    const store = createStore();
    store.set(chatStateAtom, {
      chats: new Map([
        [
          ID,
          {
            id: ID,
            title: "Sales",
            messages: [{ ...message, id: "old" }],
            createdAt: 1,
            updatedAt: 1,
          } as Chat,
        ],
      ]),
      activeChatId: ID,
    });
    const wrapper = ({ children }: { children: ReactNode }) => (
      <Provider store={store}>{children}</Provider>
    );
    renderHook(() => useChatPersistence(), { wrapper });
    await waitFor(() =>
      expect(store.get(chatStateAtom).chats.get(ID)?.messages).toEqual([
        message,
      ]),
    );
  });

  it("deletes chats from the stored history", async () => {
    await deleteStoredChats([ID]);
    expect(fetchMock).toHaveBeenCalledWith(
      `http://runtime.test/api/chat_history/chats/${ID}`,
      expect.objectContaining({ method: "DELETE" }),
    );
  });
});
