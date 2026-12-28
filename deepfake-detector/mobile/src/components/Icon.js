import React from "react";
import { View } from "react-native";

/** Small icon set drawn with views, so that no icon font has to be bundled. */
export function Icon({ name, color, size = 22 }) {
  const u = size / 22;
  const line = (style, key) => (
    <View key={key} style={[{ backgroundColor: color, borderRadius: 2 * u }, style]} />
  );
  const box = { width: size, height: size, alignItems: "center", justifyContent: "center" };

  if (name === "home") {
    const cell = { width: 7.5 * u, height: 7.5 * u };
    return (
      <View style={[box, { flexDirection: "row", flexWrap: "wrap", gap: 3 * u, padding: 2 * u }]}>
        {[0, 1, 2, 3].map((i) => line(cell, i))}
      </View>
    );
  }
  if (name === "text") {
    return (
      <View style={[box, { alignItems: "flex-start", gap: 3 * u, paddingLeft: 2 * u }]}>
        {[18, 14, 18, 9].map((width, i) => line({ width: width * u, height: 2.2 * u }, i))}
      </View>
    );
  }
  if (name === "media") {
    return (
      <View style={[box, { flexDirection: "row", gap: 2.2 * u }]}>
        {[7, 14, 19, 11, 6].map((height, i) => line({ width: 2.2 * u, height: height * u }, i))}
      </View>
    );
  }
  if (name === "history") {
    return (
      <View style={box}>
        <View
          style={{
            width: 19 * u,
            height: 19 * u,
            borderRadius: 10 * u,
            borderWidth: 2 * u,
            borderColor: color,
          }}
        />
        {line({ position: "absolute", left: 10 * u, top: 5.5 * u, width: 2 * u, height: 6.5 * u })}
        {line({ position: "absolute", left: 10 * u, top: 10 * u, width: 6 * u, height: 2 * u })}
      </View>
    );
  }
  if (name === "settings") {
    return (
      <View style={[box, { gap: 5 * u }]}>
        {[4, 11].map((left, i) => (
          <View key={i} style={{ width: 19 * u, height: 6 * u, justifyContent: "center" }}>
            {line({ height: 2 * u })}
            {line({ position: "absolute", left: left * u, width: 5 * u, height: 6 * u })}
          </View>
        ))}
      </View>
    );
  }
  const rotation = { back: "45deg", forward: "225deg" }[name];
  return (
    <View style={box}>
      <View
        style={{
          width: 10 * u,
          height: 10 * u,
          borderLeftWidth: 2.2 * u,
          borderBottomWidth: 2.2 * u,
          borderColor: color,
          transform: [{ rotate: rotation }],
        }}
      />
    </View>
  );
}
