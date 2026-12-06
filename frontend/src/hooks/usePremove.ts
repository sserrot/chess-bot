import { useCallback, useMemo, useState } from "react";
import type React from "react";

export interface QueuedPremove {
  from: string;
  to: string;
  promotion?: string;
}

export function usePremove() {
  const [premove, setPremove] = useState<QueuedPremove | null>(null);
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);

  const clearPremove = useCallback(() => {
    setPremove(null);
    setSelectedSquare(null);
  }, []);

  const queuePremove = useCallback((from: string, to: string, promotion = "q") => {
    if (from === to) {
      setSelectedSquare(null);
      return false;
    }
    setPremove({ from, to, promotion });
    setSelectedSquare(null);
    return true;
  }, []);

  const premoveSquareStyles = useMemo<Record<string, React.CSSProperties>>(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (premove) {
      styles[premove.from] = { backgroundColor: "rgba(239, 68, 68, 0.42)" };
      styles[premove.to] = { backgroundColor: "rgba(249, 115, 22, 0.50)" };
    } else if (selectedSquare) {
      styles[selectedSquare] = { backgroundColor: "rgba(56, 189, 248, 0.40)" };
    }
    return styles;
  }, [premove, selectedSquare]);

  return {
    premove,
    selectedSquare,
    setSelectedSquare,
    queuePremove,
    clearPremove,
    premoveSquareStyles,
  };
}
