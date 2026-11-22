// The small row of actions that appears beside a message on hover.

import { GitFork, Pencil, RotateCcw, ThumbsDown, ThumbsUp, Undo2 } from "lucide-react";
import { useState } from "react";
import { errorText } from "../../core/http";
import type { Block, UserBlock } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { toast } from "../../ui/form";
import { Menu } from "../../ui/Menu";
import { CopyButton } from "../blocks";
import { forkAt, isCommand, retryFrom, rewindTo, type RewindMode } from "./actions";

const m = defineMessages(
  {
    edit: "Edit and send again",
    retry: "Send again from here",
    rewind: "Return to this message",
    conversation: "Rewind the conversation",
    conversationHint: "files stay as they are",
    code: "Restore the files",
    codeHint: "conversation stays",
    both: "Rewind both",
    fork: "Continue in a copy",
    forked: "Opened a copy of the session up to this message.",
    helpful: "Helpful response",
    unhelpful: "Needs improvement",
  },
  {
    edit: "编辑后重新发送",
    retry: "从这里重新发送",
    rewind: "回到这条消息",
    conversation: "回退对话",
    conversationHint: "文件保持不变",
    code: "恢复文件",
    codeHint: "对话保持不变",
    both: "两者都回退",
    fork: "在副本中继续",
    forked: "已打开截至这条消息的会话副本。",
    helpful: "回答有帮助",
    unhelpful: "回答待改进",
  },
);

const FEEDBACK_KEY = "koder.feedback";
type Vote = "up" | "down";

function readFeedback(): Record<string, Vote> {
  try {
    const raw = JSON.parse(localStorage.getItem(FEEDBACK_KEY) ?? "{}");
    return raw && typeof raw === "object" ? (raw as Record<string, Vote>) : {};
  } catch {
    return {};
  }
}

function writeFeedback(key: string, vote: Vote | null) {
  try {
    const map = readFeedback();
    if (vote) {
      map[key] = vote;
      const keys = Object.keys(map);
      if (keys.length > 400) {
        for (const old of keys.slice(0, keys.length - 400)) delete map[old];
      }
    } else {
      delete map[key];
    }
    localStorage.setItem(FEEDBACK_KEY, JSON.stringify(map));
  } catch {
    /* ignore storage quota errors */
  }
}

export function AssistantFeedback({ session, blockId }: { session: string; blockId: string }) {
  useLang();
  const key = `${session}:${blockId}`;
  const [vote, setVote] = useState<Vote | null>(() => readFeedback()[key] ?? null);

  const toggle = (next: Vote) => {
    const resolved = vote === next ? null : next;
    setVote(resolved);
    writeFeedback(key, resolved);
  };

  return (
    <>
      <button
        type="button"
        className="icon-btn feedback-btn"
        data-vote={vote === "up" ? "up" : undefined}
        aria-pressed={vote === "up"}
        aria-label={m("helpful")}
        title={m("helpful")}
        onClick={() => toggle("up")}
      >
        <ThumbsUp size={13} strokeWidth={1.75} />
      </button>
      <button
        type="button"
        className="icon-btn feedback-btn"
        data-vote={vote === "down" ? "down" : undefined}
        aria-pressed={vote === "down"}
        aria-label={m("unhelpful")}
        title={m("unhelpful")}
        onClick={() => toggle("down")}
      >
        <ThumbsDown size={13} strokeWidth={1.75} />
      </button>
    </>
  );
}

interface Props {
  session: string;
  blocks: Block[];
  block: UserBlock;
  /** A turn is running: nothing can be rewound until it ends. */
  busy: boolean;
  onOpen: (session: string) => void;
}

async function run(work: () => Promise<unknown>) {
  try {
    await work();
  } catch (error) {
    toast(errorText(error), "error");
  }
}

export function UserActions({ session, blocks, block, busy, onOpen }: Props) {
  useLang();
  if (block.steer || isCommand(block.text)) {
    return (
      <div className="message-actions">
        <CopyButton text={block.text} />
      </div>
    );
  }
  const rewind = (mode: RewindMode) => void run(() => rewindTo(session, blocks, block, mode));
  return (
    <div className="message-actions">
      <CopyButton text={block.text} />
      <button
        className="icon-btn"
        disabled={busy}
        title={m("edit")}
        aria-label={m("edit")}
        onClick={() => rewind("conversation")}
      >
        <Pencil size={13} strokeWidth={1.75} />
      </button>
      <button
        className="icon-btn"
        disabled={busy}
        title={m("retry")}
        aria-label={m("retry")}
        onClick={() => void run(() => retryFrom(session, blocks, block))}
      >
        <RotateCcw size={13} strokeWidth={1.75} />
      </button>
      <Menu
        className="icon-btn"
        label={m("rewind")}
        groups={[
          {
            items: [
              { label: m("conversation"), hint: m("conversationHint"), disabled: busy, onSelect: () => rewind("conversation") },
              { label: m("code"), hint: m("codeHint"), disabled: busy, onSelect: () => rewind("code") },
              { label: m("both"), disabled: busy, onSelect: () => rewind("both") },
            ],
          },
        ]}
      >
        <Undo2 size={13} strokeWidth={1.75} />
      </Menu>
      <button
        className="icon-btn"
        title={m("fork")}
        aria-label={m("fork")}
        onClick={() =>
          void run(async () => {
            const id = await forkAt(session, blocks, block);
            toast(m("forked"));
            onOpen(id);
          })
        }
      >
        <GitFork size={13} strokeWidth={1.75} />
      </button>
    </div>
  );
}
