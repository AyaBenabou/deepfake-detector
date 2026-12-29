import React, { useEffect, useRef } from "react";
import { AccessibilityInfo, ActivityIndicator, Animated, Easing, Platform, Pressable, StyleSheet, Text, View } from "react-native";

import { colors, radius, shadow, space, type } from "../theme";

export function Card({ style, children }) {
  return <View style={[styles.card, style]}>{children}</View>;
}

/** Fades its content in once, when it is mounted. */
export function Reveal({ children, style }) {
  const progress = useRef(new Animated.Value(0)).current;
  useEffect(() => {
    let active = true;
    let animation;
    AccessibilityInfo.isReduceMotionEnabled().then((reduced) => {
      if (!active) return;
      if (reduced) {
        progress.setValue(1);
        return;
      }
      animation = Animated.timing(progress, {
        toValue: 1,
        duration: 320,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: Platform.OS !== "web",
      });
      animation.start();
    });
    return () => {
      active = false;
      animation?.stop();
    };
  }, [progress]);
  const translateY = progress.interpolate({ inputRange: [0, 1], outputRange: [12, 0] });
  return <Animated.View style={[style, { opacity: progress, transform: [{ translateY }] }]}>{children}</Animated.View>;
}

export function Button({ title, onPress, disabled, loading, variant = "primary" }) {
  const primary = variant === "primary";
  const textColor = primary ? colors.onDark : variant === "danger" ? colors.ai : colors.accent;
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: !!(disabled || loading), busy: !!loading }}
      disabled={disabled || loading}
      onPress={onPress}
      style={({ pressed }) => [
        styles.button,
        primary ? styles.buttonPrimary : styles.buttonSecondary,
        disabled && !loading && styles.buttonDisabled,
        pressed && styles.pressed,
      ]}
    >
      {loading && <ActivityIndicator color={textColor} />}
      <Text style={[styles.buttonText, { color: textColor }]}>{title}</Text>
    </Pressable>
  );
}

export function Badge({ label, color = colors.accent, background = colors.accentSoft, style }) {
  return (
    <View style={[styles.badge, { backgroundColor: background }, style]}>
      <Text style={[styles.badgeText, { color }]}>{label}</Text>
    </View>
  );
}

export function ErrorBanner({ message, onRetry }) {
  if (!message) return null;
  return (
    <View style={styles.error} accessibilityRole="alert" accessibilityLiveRegion="polite">
      <Text style={styles.errorText}>{message}</Text>
      {onRetry && (
        <Pressable accessibilityRole="button" hitSlop={10} onPress={onRetry}>
          <Text style={styles.errorAction}>Réessayer</Text>
        </Pressable>
      )}
    </View>
  );
}

export function EmptyState({ title, body, children }) {
  return (
    <Card style={styles.empty}>
      <Text style={[type.title, styles.centered]}>{title}</Text>
      <Text style={[type.body, styles.centered]}>{body}</Text>
      {children}
    </Card>
  );
}

/** Placeholder shown while an analysis runs. It carries no progress value on purpose. */
export function LoadingCard({ title, body }) {
  const pulse = useRef(new Animated.Value(1)).current;
  useEffect(() => {
    let active = true;
    let animation;
    AccessibilityInfo.isReduceMotionEnabled().then((reduced) => {
      if (!active || reduced) return;
      const step = (toValue) =>
        Animated.timing(pulse, { toValue, duration: 700, useNativeDriver: Platform.OS !== "web" });
      animation = Animated.loop(Animated.sequence([step(0.45), step(1)]));
      animation.start();
    });
    return () => {
      active = false;
      animation?.stop();
    };
  }, [pulse]);
  return (
    <Card>
      <Text style={type.heading}>{title}</Text>
      <Text style={type.small}>{body}</Text>
      <Animated.View style={{ opacity: pulse, gap: space.sm }}>
        {["100%", "86%", "94%", "58%"].map((width) => (
          <View key={width} style={[styles.skeleton, { width }]} />
        ))}
      </Animated.View>
    </Card>
  );
}

export function Segmented({ options, value, onChange }) {
  return (
    <View style={styles.segmented}>
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <Pressable
            key={option.value}
            accessibilityRole="button"
            accessibilityState={{ selected }}
            onPress={() => onChange(option.value)}
            style={[styles.segment, selected && styles.segmentSelected]}
          >
            <Text style={[styles.segmentText, selected && { color: colors.ink }]}>{option.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.line,
    padding: space.xl,
    gap: space.md,
    ...shadow,
  },
  button: {
    minHeight: 50,
    borderRadius: radius.md,
    paddingHorizontal: space.lg,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: space.sm,
  },
  buttonPrimary: { backgroundColor: colors.accent },
  buttonSecondary: { backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.line },
  buttonDisabled: { opacity: 0.42 },
  buttonText: { fontSize: 15, fontWeight: "700" },
  pressed: { opacity: 0.8 },
  badge: { alignSelf: "flex-start", borderRadius: 20, paddingHorizontal: 10, paddingVertical: 4 },
  badgeText: { fontSize: 12, fontWeight: "700" },
  error: {
    backgroundColor: colors.aiSoft,
    borderRadius: radius.md,
    padding: space.md,
    flexDirection: "row",
    alignItems: "center",
    gap: space.md,
  },
  errorText: { flex: 1, color: colors.ai, fontSize: 14, lineHeight: 19 },
  errorAction: { color: colors.ai, fontWeight: "700", fontSize: 14 },
  empty: { alignItems: "center", paddingVertical: space.xxl },
  centered: { textAlign: "center" },
  skeleton: { height: 12, borderRadius: 6, backgroundColor: colors.sunken },
  segmented: { flexDirection: "row", backgroundColor: colors.sunken, borderRadius: radius.md, padding: 3, gap: 3 },
  segment: { flex: 1, minHeight: 38, borderRadius: 11, alignItems: "center", justifyContent: "center" },
  segmentSelected: { backgroundColor: colors.surface, ...shadow },
  segmentText: { fontSize: 13, fontWeight: "700", color: colors.inkMuted },
});
