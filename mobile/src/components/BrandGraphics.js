import React from "react";
import { StyleSheet, Text, View } from "react-native";

import { colors } from "../theme";

export function ShieldMark({ small = false }) {
  return (
    <View style={[styles.shield, small && styles.shieldSmall]}>
      <View style={[styles.shieldInner, small && styles.shieldInnerSmall]}>
        <Text style={[styles.play, small && styles.playSmall]}>{"\u25B6"}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  shield: {
    width: 42,
    height: 48,
    padding: 3,
    borderRadius: 14,
    borderBottomLeftRadius: 19,
    borderBottomRightRadius: 19,
    backgroundColor: colors.accent,
    alignItems: "center",
    justifyContent: "center",
  },
  shieldSmall: { width: 34, height: 38, padding: 2, borderRadius: 11, borderBottomLeftRadius: 15, borderBottomRightRadius: 15 },
  shieldInner: {
    width: "100%",
    height: "100%",
    borderWidth: 1.5,
    borderColor: colors.onDark,
    borderRadius: 11,
    borderBottomLeftRadius: 15,
    borderBottomRightRadius: 15,
    alignItems: "center",
    justifyContent: "center",
  },
  shieldInnerSmall: { borderRadius: 8, borderBottomLeftRadius: 11, borderBottomRightRadius: 11, borderWidth: 1 },
  play: { color: colors.onDark, fontSize: 18, marginLeft: 2 },
  playSmall: { fontSize: 14 },
});
